"""
app.py - SmartPack 3D Streamlit UI (휴대폰용 한 줄 흐름 화면)

실행:
    python -m streamlit run app.py

화면 흐름 (위에서 아래로):
1. 물건 등록   - 📷 사진으로 크기 재기(카드/마커 기준, 가이드 카메라, 물건 탭 + GrabCut) / 🎤 음성 입력
2. 물건 직접 등록 - 사진으로 잰 크기가 자동으로 채워지고, 확인 후 추가
3. 등록된 물건 목록 (삭제)
4. 가방 크기 설정
5. 3D 가방 배치 결과

화면 구성은 프론트 담당 팀원의 디자인을 따르고, 측정·배치 로직은
vision.py / packing.py / llm_service.py / plot3d.py 를 호출합니다.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from llm_service import ItemAdvice, ItemAdvisor, create_advisor
from packing import COLORS, ORIENT_FREE, ORIENT_OPTIONS, ORIENT_UPRIGHT, Item, pack_items, volume
from photo_helper import guide_camera, tap_image
from plot3d import make_figure
import vision
from vision import (
    ARUCO_DICTS, CARD_H_CM, CARD_W_CM, DEFAULT_MARKER_CM, REF_CARD, REF_MARKER,
    ItemEstimate, MarkerDetector, ObjectMeasurer, PhotoMeasurement, SizeEstimator, decode_image,
)

MARKER_PDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "markers", "aruco_id7_6cm_A4.pdf")
MODE_CARD = "체크카드 (간편)"
MODE_MARKER = "ArUco 마커 (정밀)"
PHOTO_UPLOAD = "사진 올리기"
PHOTO_GUIDE = "가이드 카메라"
PHOTO_BASIC = "기본 카메라"
SIDE_FACE = "앞면에 대기 (추천)"
SIDE_BESIDE = "옆에 세우기"
SOURCE_MANUAL = "직접 입력"
SOURCE_PHOTO = "사진 추정"

EXAMPLE_ITEMS = [
    dict(name="노트북", width=32.0, depth=22.0, height=2.0, weight=1.4, fragile=True, max_load=3.0, orient=ORIENT_FREE),
    dict(name="책", width=21.0, depth=28.0, height=3.0, weight=0.7, fragile=False, max_load=None, orient=ORIENT_FREE),
    dict(name="필통", width=18.0, depth=6.0, height=5.0, weight=0.3, fragile=False, max_load=None, orient=ORIENT_FREE),
    dict(name="텀블러", width=8.0, depth=8.0, height=20.0, weight=0.4, fragile=False, max_load=None, orient=ORIENT_UPRIGHT),
    dict(name="과자 상자", width=15.0, depth=10.0, height=6.0, weight=0.1, fragile=True, max_load=None, orient=ORIENT_FREE),
]

# 입력 칸 기본값 (사진 추정 결과로 채워질 수 있도록 세션 상태 키로 관리)
FORM_DEFAULTS = dict(f_name="", f_w=10.0, f_d=10.0, f_h=10.0, f_kg=0.5, f_fragile=False, f_load=None,
                     f_orient=ORIENT_FREE, f_source=SOURCE_MANUAL)


# --------------------------------------------------------------------------- #
# 페이지 설정과 세션 상태
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="SmartPack 3D", page_icon="🎒", layout="wide")

if "items" not in st.session_state:
    st.session_state["items"] = []
for k, v in FORM_DEFAULTS.items():
    st.session_state.setdefault(k, v)


@st.cache_resource
def _cached_measurer(dict_name: str, code_version: float) -> ObjectMeasurer:
    return ObjectMeasurer(detector=MarkerDetector(ARUCO_DICTS[dict_name]))


def get_measurer(dict_name: str) -> ObjectMeasurer:
    # vision.py가 바뀌면(배포 업데이트) 예전 객체를 재사용하지 않도록 파일 수정 시각을 캐시 키에 넣습니다.
    return _cached_measurer(dict_name, os.path.getmtime(vision.__file__))


@st.cache_resource
def get_advisor() -> ItemAdvisor:
    return create_advisor()


def next_id() -> int:
    return max((it["id"] for it in st.session_state["items"]), default=0) + 1


# --------------------------------------------------------------------------- #
# 사진 입력 / 측정 도우미
# --------------------------------------------------------------------------- #
class PhotoInput:
    """사진 한 장에 대한 입력 묶음: 사진, 물건 탭 위치, (가이드 카메라의) 기준 칸 위치."""

    def __init__(self, data: Optional[bytes] = None, seed=None, ref_roi=None, box=None) -> None:
        self.data = data
        self.seed = seed
        self.ref_roi = ref_roi
        self.box = box


def photo_input(label: str, key: str, reference: str, layout: str = "beside") -> PhotoInput:
    """사진 입력: 올리기 / 가이드 카메라 / 기본 카메라 중 선택하고, 물건을 한 번 탭하게 합니다."""
    how = st.radio(f"{label} 입력 방법", [PHOTO_UPLOAD, PHOTO_GUIDE, PHOTO_BASIC], horizontal=True,
                   key=f"{key}_how")

    if how == PHOTO_GUIDE:
        st.caption("휴대폰은 https 주소(배포된 앱)에서만 카메라가 켜집니다. PC는 localhost에서 바로 됩니다.")
        shot = guide_camera(reference, key=f"{key}_guide_{layout}", layout=layout)
        return PhotoInput(shot.image_bytes, shot.seed, shot.ref_roi if reference == REF_CARD else None, shot.box)

    if how == PHOTO_BASIC:
        cam = st.camera_input(label, key=f"{key}_camera", label_visibility="collapsed")
        data = cam.getvalue() if cam is not None else None
    else:
        up = st.file_uploader(label, type=["jpg", "jpeg", "png"], key=f"{key}_upload",
                              label_visibility="collapsed")
        data = up.getvalue() if up is not None else None
    if data is None:
        return PhotoInput()

    if layout == "face":
        tap_default, tap_label = False, "👆 물건을 탭해서 지정 (선택 - 안 하면 카드 위치에서 물건을 찾음)"
    else:
        tap_default, tap_label = True, "👆 물건을 탭해서 지정 (추천)"
    seed = box = None
    if st.toggle(tap_label, value=tap_default, key=f"{key}_tap_on",
                 help="한 번 누르면 그 점을 기준으로, 끌어서 네모로 감싸면 그 안에서 물건만 오려냅니다(OpenCV GrabCut). "
                      "투명하거나 색이 여러 개인 물건(예: 펌프 달린 로션)은 네모로 감싸는 게 정확합니다."):
        seed, box = tap_image(data, key=f"{key}_tap_{hash(data) & 0xFFFFFFFF:x}")
        if seed is None and box is None:
            st.caption("아직 지정하지 않았습니다. 지정하지 않으면 자동 인식으로 측정합니다.")
    return PhotoInput(data, seed, box=box)


def roi_input(key: str, label: str) -> Optional[Tuple[float, float, float, float]]:
    """카드를 못 찾을 때 카드가 있는 영역을 사각형으로 지정합니다(선택)."""
    if not st.checkbox(label, key=f"{key}_roi_on"):
        return None
    c1, c2 = st.columns(2)
    x = c1.slider("좌우 범위 (%)", 0, 100, (5, 95), key=f"{key}_rx")
    y = c2.slider("상하 범위 (%)", 0, 100, (5, 95), key=f"{key}_ry")
    return (x[0] / 100, y[0] / 100, x[1] / 100, y[1] / 100)


def measure_photo(measurer: ObjectMeasurer, data: bytes, marker_cm: float, view: str, reference: str,
                  card_roi=None, seed=None, ref_on_object: bool = False, box=None
                  ) -> Tuple[PhotoMeasurement, Optional[np.ndarray]]:
    """사진 bytes를 디코딩해 측정합니다. 디코딩 오류도 실패 결과로 바꿉니다."""
    try:
        img = decode_image(data)
    except ValueError as e:
        return PhotoMeasurement.failed(str(e), reference=reference), None
    if view == "top":
        return measurer.measure_top(img, marker_cm, reference=reference, card_roi=card_roi, seed=seed, box=box), img
    return measurer.measure_side(img, marker_cm, reference=reference, card_roi=card_roi, seed=seed,
                                 ref_on_object=ref_on_object, box=box), img


def run_estimation(name: str, marker_cm: float, dict_name: str, reference: str,
                   top_in: PhotoInput, side_in: PhotoInput, card_roi_top, card_roi_side,
                   side_face: bool) -> None:
    """사진 측정 -> 결과 통합 -> LLM 보조 판정. 결과는 세션에 저장합니다."""
    measurer = get_measurer(dict_name)
    top, top_img = measure_photo(measurer, top_in.data, marker_cm, "top", reference,
                                 card_roi_top or top_in.ref_roi, top_in.seed, box=top_in.box)
    side = None
    if side_in.data is not None:
        side, _ = measure_photo(measurer, side_in.data, marker_cm, "side", reference,
                                card_roi_side or side_in.ref_roi, side_in.seed, ref_on_object=side_face,
                                box=side_in.box)
    est = SizeEstimator().combine(top, side)
    # LLM은 카테고리/주의/방향 힌트만 판정합니다. 치수는 사용하지 않습니다.
    jpeg = cv2.imencode(".jpg", top_img)[1].tobytes() if top_img is not None else None
    advice = get_advisor().advise(name or "물건", jpeg)
    st.session_state["estimate"] = dict(name=name, est=est, top=top, side=side, advice=advice)


def fill_form_from_estimate() -> None:
    """추정 결과를 '2. 물건 직접 등록' 입력 칸에 채웁니다(버튼 콜백)."""
    res = st.session_state.get("estimate")
    if not res:
        return
    est: ItemEstimate = res["est"]
    if res["name"]:
        st.session_state["f_name"] = res["name"]
    for key, value in (("f_w", est.width), ("f_d", est.depth), ("f_h", est.height)):
        if value is not None:
            st.session_state[key] = float(value)
    advice: ItemAdvice = res["advice"]
    if advice.available and advice.fragile is not None:
        st.session_state["f_fragile"] = bool(advice.fragile)
    st.session_state["f_source"] = SOURCE_PHOTO
    st.session_state["fill_msg"] = "아래 ‘2. 물건 직접 등록’에 크기를 채웠습니다. 값을 확인하고 ➕ 물건 추가를 누르세요."


def show_estimate_result() -> None:
    res = st.session_state.get("estimate")
    if res is None:
        return
    est: ItemEstimate = res["est"]
    top: Optional[PhotoMeasurement] = res["top"]
    side: Optional[PhotoMeasurement] = res["side"]
    advice: ItemAdvice = res["advice"]

    st.markdown("#### 측정 결과")
    found = []
    for label, m in (("상면", top), ("측면", side)):
        if m is not None:
            found.append(f"{label}: {'기준 감지됨' if m.marker_found else '기준 못 찾음'}")
    if found:
        st.caption(" / ".join(found))

    c1, c2, c3 = st.columns(3)
    c1.metric("가로 (cm)", "-" if est.width is None else f"{est.width:.1f}")
    c2.metric("깊이 (cm)", "-" if est.depth is None else f"{est.depth:.1f}")
    c3.metric("높이 (cm)", "-" if est.height is None else f"{est.height:.1f}")
    if est.has_any_dim:
        st.caption(f"측정 신뢰도: {est.confidence_label} ({est.confidence:.0%})")

    for err in est.errors:
        st.error(err)
    for w in dict.fromkeys(est.warnings):
        st.warning(w)

    for lbl, m in (("상면 측정 검증", top), ("측면 측정 검증", side)):
        if m is not None and m.preview_bgr is not None:
            st.image(cv2.cvtColor(m.preview_bgr, cv2.COLOR_BGR2RGB), caption=lbl, width="stretch")
    if top is not None and top.preview_bgr is not None:
        st.caption("초록: 기준(카드·마커) / 빨강: 물건 윤곽 / 노란 점·하늘색 네모: 지정한 위치. "
                   "윤곽이 물건 일부만 잡히거나 배경으로 번지면, 물건 전체를 손가락으로 끌어 네모로 감싸 보세요.")

    if advice.available:
        fragile_txt = "예" if advice.fragile else ("아니오" if advice.fragile is False else "-")
        st.info(f"AI 보조 판정(참고용) · 종류: {advice.category or '-'} · 깨짐 주의: {fragile_txt} · "
                f"권장 방향: {advice.orientation_hint or '-'}")

    st.button("⬇️ 이 크기로 입력 칸 채우기", type="primary", width="stretch",
              disabled=not est.has_any_dim, on_click=fill_form_from_estimate)


# --------------------------------------------------------------------------- #
# 화면
# --------------------------------------------------------------------------- #
st.title("🎒 SmartPack 3D")
st.subheader("AI 사물 인식 기반 스마트 가방 정리 서비스")
st.write("가방에 넣을 물건을 등록하고 효율적으로 정리해 보세요!")

st.divider()

# 1. 물건 등록 ------------------------------------------------------------------
st.header("1. 물건 등록")
tab1, tab2 = st.tabs(["📷 사진으로 크기 재기", "🎤 음성 입력"])

with tab1:
    st.write("물건과 **크기 기준(체크카드 또는 마커)** 을 같이 찍으면 cm 크기를 계산해 아래 입력 칸에 채워 줍니다.")
    mode = st.radio("크기 기준", [MODE_CARD, MODE_MARKER], horizontal=True, key="ref_mode",
                    help="사진에는 거리 정보가 없어서, 크기를 아는 물체를 함께 찍어야 cm를 계산할 수 있습니다.")
    reference = REF_CARD if mode == MODE_CARD else REF_MARKER
    ref_word = "카드" if reference == REF_CARD else "마커"

    marker_cm, dict_name = DEFAULT_MARKER_CM, "DICT_4X4_50"
    if reference == REF_MARKER:
        if os.path.exists(MARKER_PDF):
            with open(MARKER_PDF, "rb") as f:
                st.download_button("📄 인쇄용 마커 받기 (A4, 한 변 6cm)", f.read(),
                                   file_name="SmartPack_마커_6cm_A4.pdf", mime="application/pdf")
        if st.checkbox("마커 크기 직접 입력", key="marker_custom",
                       help="화면에 띄운 마커나 다른 크기로 인쇄한 마커를 쓸 때만 켜세요."):
            marker_cm = st.number_input("마커 한 변의 실제 길이 (cm)", min_value=0.5, max_value=50.0,
                                        value=DEFAULT_MARKER_CM, step=0.05)
        st.caption("마커를 **배율 100%** 로 인쇄해 물건 바로 옆에 두세요.")
    else:
        st.caption(f"체크카드·학생증(규격 {CARD_W_CM} × {CARD_H_CM:.2f}cm)을 물건 **바로 옆**에 두세요. "
                   "카드 번호 면은 뒤집어도 됩니다.")

    photo_name = st.text_input("물건 이름 (선택)", key="photo_name", placeholder="예: 필통")

    st.markdown("**① 위에서 찍은 사진 (가로·깊이)**")
    st.caption(f"바닥에 물건과 {ref_word}를 놓고 **위에서 수직으로** 찍으세요.")
    top_in = photo_input("상면 사진", "top", reference)
    card_roi_top = roi_input("top_card", "카드 영역 직접 지정 (카드를 못 찾을 때)") if reference == REF_CARD else None

    card_roi_side = None
    with st.expander("② 높이 사진 (선택)"):
        side_how = st.radio("높이 촬영 방법", [SIDE_FACE, SIDE_BESIDE], key="side_method", horizontal=True)
        side_face = side_how == SIDE_FACE
        if side_face:
            st.caption(f"{ref_word}를 물건 **앞면 가운데에 평평하게** 대고, 그 면을 **정면에서** 찍으세요.")
        else:
            st.caption(f"{ref_word}를 물건 **바로 옆에 똑바로 세우고** 옆에서 찍으세요.")
        side_in = photo_input("측면 사진", "side", reference, layout="face" if side_face else "beside")
        if reference == REF_CARD:
            card_roi_side = roi_input("side_card", "카드 영역 직접 지정 (카드를 못 찾을 때)")

    if st.button("✨ AI 크기 재기", type="primary", width="stretch"):
        if top_in.data is None:
            st.error("① 위에서 찍은 사진을 먼저 올려 주세요.")
        else:
            with st.spinner(f"{ref_word} 기준으로 크기를 재는 중..."):
                run_estimation(photo_name.strip(), marker_cm, dict_name, reference,
                               top_in, side_in, card_roi_top, card_roi_side, side_face)

    if st.session_state.get("fill_msg"):
        st.success(st.session_state.pop("fill_msg"))
    show_estimate_result()

with tab2:
    st.write("음성 파일을 등록하세요. (음성으로 물건 등록은 준비 중입니다.)")
    audio = st.file_uploader("음성 파일 선택", type=["wav", "mp3", "m4a"])
    if audio is not None:
        st.audio(audio)

st.divider()

# 2. 물건 직접 등록 --------------------------------------------------------------
st.header("2. 물건 직접 등록")
if st.session_state["f_source"] == SOURCE_PHOTO:
    st.info("📷 사진으로 잰 크기가 채워져 있습니다. 확인 후 추가하세요.")

with st.form("item_form"):
    name = st.text_input("물건 이름", key="f_name")
    col1, col2, col3 = st.columns(3)
    with col1:
        width = st.number_input("가로(cm)", min_value=0.1, step=0.5, key="f_w")
    with col2:
        depth = st.number_input("깊이(cm)", min_value=0.1, step=0.5, key="f_d")
    with col3:
        height = st.number_input("높이(cm)", min_value=0.1, step=0.5, key="f_h")
    weight = st.number_input("무게(kg)", min_value=0.0, step=0.1, key="f_kg")
    fragile = st.checkbox("깨짐/눌림 주의 물건", key="f_fragile",
                          help="나중에(위쪽에) 넣습니다. 버팀 무게를 비워 두면 위에 아무것도 올리지 않습니다.")
    max_load = st.number_input("버팀 무게(kg, 선택)", min_value=0.0, step=0.1, key="f_load",
                               placeholder="비워 두면: 일반 물건은 제한 없음, 주의 물건은 0kg",
                               help="이 물건 위에 올라갈 수 있는 최대 무게")
    orient = st.selectbox("물건 방향", options=ORIENT_OPTIONS, key="f_orient",
                          help="자유: 6방향 회전 / 세우기 고정: 높이 방향 유지 / 완전 고정: 입력한 방향 그대로")
    submitted = st.form_submit_button("➕ 물건 추가")

if submitted:
    if name.strip():
        st.session_state["items"].append(dict(
            id=next_id(), name=name.strip(), width=width, depth=depth, height=height, weight=weight,
            fragile=fragile, max_load=max_load, orient=orient, source=st.session_state["f_source"],
        ))
        st.success(f"{name.strip()} 등록 완료!")
        # 다음 물건 입력을 위해 칸 초기화
        for k, v in FORM_DEFAULTS.items():
            st.session_state.pop(k, None)
        st.session_state.pop("estimate", None)
        st.rerun()
    else:
        st.warning("물건 이름을 입력해 주세요.")

st.divider()

# 3. 물건 목록 및 삭제 -----------------------------------------------------------
st.header("3. 등록된 물건 목록")
st.write(f"현재 등록된 물건: {len(st.session_state['items'])}개")

if st.session_state["items"]:
    for item in list(st.session_state["items"]):
        col1, col2 = st.columns([4, 1])
        with col1:
            tags = []
            if item.get("fragile"):
                tags.append("⚠️주의")
            if item.get("orient", ORIENT_FREE) != ORIENT_FREE:
                tags.append(item["orient"])
            if item.get("source") == SOURCE_PHOTO:
                tags.append("📷사진")
            st.write(f"📦 **{item['name']}** ({item['width']:g} × {item['depth']:g} × {item['height']:g}cm, "
                     f"{item['weight']:g}kg) {' '.join(tags)}")
        with col2:
            if st.button("🗑️ 삭제", key=f"delete_{item['id']}"):
                st.session_state["items"].remove(item)
                st.rerun()
    if st.button("전체 삭제"):
        st.session_state["items"] = []
        st.rerun()
else:
    st.info("아직 등록된 물건이 없습니다.")
    if st.button("예시 물건 5개 넣기"):
        st.session_state["items"] = [dict(id=i + 1, source=SOURCE_MANUAL, **e) for i, e in enumerate(EXAMPLE_ITEMS)]
        st.rerun()

st.divider()

# 4. 가방 크기 설정 --------------------------------------------------------------
st.header("4. 가방 크기 설정")
col1, col2, col3 = st.columns(3)
with col1:
    bin_w = st.number_input("가방 가로(cm)", min_value=1.0, value=40.0)
with col2:
    bin_d = st.number_input("가방 깊이(cm)", min_value=1.0, value=30.0)
with col3:
    bin_h = st.number_input("가방 높이(cm)", min_value=1.0, value=25.0)
st.caption(f"가방 전체 부피: {volume(bin_w, bin_d, bin_h):,.0f} cm³")

st.divider()

# 5. 3D 자동 배치 결과 -----------------------------------------------------------
st.header("5. 3D 가방 배치 결과")

item_objects = [
    Item(name=it["name"], width=it["width"], depth=it["depth"], height=it["height"],
         color=COLORS[i % len(COLORS)], weight=it["weight"], fragile=it["fragile"],
         max_load=it.get("max_load"), orient=it["orient"])
    for i, it in enumerate(st.session_state["items"])
]
signature = (
    tuple((o.name, o.width, o.depth, o.height, o.weight, o.fragile, o.max_load, o.orient) for o in item_objects),
    (bin_w, bin_d, bin_h),
)

if st.button("✨ 3D 자동 정리 실행", type="primary"):
    if not item_objects:
        st.warning("먼저 물건을 등록해 주세요.")
    else:
        placed, unpacked = pack_items(item_objects, bin_w, bin_d, bin_h)
        st.session_state["last_placed"] = placed
        st.session_state["last_unpacked"] = unpacked
        st.session_state["last_signature"] = signature

if "last_placed" in st.session_state:
    if st.session_state["last_signature"] != signature:
        st.warning("물건이나 가방 크기가 변경되었습니다. 3D 자동 정리를 다시 실행해 주세요.")
    else:
        placed = st.session_state["last_placed"]
        unpacked = st.session_state["last_unpacked"]
        total = volume(bin_w, bin_d, bin_h)
        used = sum(volume(p.width, p.depth, p.height) for p in placed)
        utilization = 100 * used / total if total else 0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("배치 성공", f"{len(placed)}개 / {len(item_objects)}개")
        m2.metric("공간 활용률", f"{utilization:.1f}%")
        m3.metric("총 무게", f"{sum(p.item.weight for p in placed):.2f} kg")
        m4.metric("미배치 물건", f"{len(unpacked)}개")

        st.subheader("3D 자동 배치 시각화")
        st.plotly_chart(make_figure(placed, bin_w, bin_d, bin_h), width="stretch")
        st.caption("그래프 위 버튼으로 3D·위·앞·옆 시점을 바꿀 수 있습니다. 손가락으로 돌리고 확대할 수 있어요.")

        st.subheader("물건별 배치 위치")
        if placed:
            st.dataframe([
                {"물건": p.item.name, "X": round(p.x, 1), "Y": round(p.y, 1), "Z": round(p.z, 1),
                 "가로": round(p.width, 1), "깊이": round(p.depth, 1), "높이": round(p.height, 1)}
                for p in placed
            ], width="stretch", hide_index=True)
        if unpacked:
            st.warning("배치하지 못한 물건: " + ", ".join(o.name for o in unpacked)
                       + " (공간 부족, 받침 부족 또는 버팀 무게 초과)")
else:
    st.info("물건을 등록하고 가방 크기를 설정한 뒤 '3D 자동 정리 실행'을 눌러 주세요.")
