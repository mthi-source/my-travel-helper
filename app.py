"""app.py - Giao dien Streamlit cho MyTravelHelper.

Chay local:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

import travel_helper as th

st.set_page_config(page_title="MyTravelHelper", page_icon="🧳", layout="wide")

EMOJI = {"positive": "😊", "neutral": "😐", "negative": "😞", "neutral/mixed": "😐"}

SAMPLES = {
    "Review khách sạn (VI)": "Khách sạn nằm ngay trung tâm, rất tiện đi lại. Phòng sạch sẽ nhưng hơi nhỏ. "
    "Đồ ăn sáng ngon, nhân viên thân thiện. Tuy nhiên giá hơi đắt so với chất lượng.",
    "Review nhà hàng (VI)": "Món ăn rất ngon và đậm đà. Nhân viên phục vụ chậm và thái độ không tốt. Giá hợp lý.",
    "Hotel review (EN)": "The location is perfect and the staff were very friendly, but the room was dirty "
    "and the breakfast was disappointing. Too expensive for what you get.",
    "Yêu cầu du lịch (VI)": "Mình muốn đi Đà Lạt 3 ngày 2 đêm cho 4 người, ngân sách 10 triệu, "
    "gợi ý giúp mình lịch trình và chỗ ở nhé.",
}


# --- Moi model chi duoc nap MOT LAN nho st.cache_resource -------------------
@st.cache_resource(show_spinner="Đang tải model cảm xúc (lần đầu sẽ hơi lâu)...")
def get_sentiment():
    return th.load_sentiment()


@st.cache_resource(show_spinner="Đang tải model zero-shot (lần đầu sẽ hơi lâu)...")
def get_zeroshot():
    return th.load_zeroshot()


@st.cache_resource(show_spinner="Đang tải model NER (lần đầu sẽ hơi lâu)...")
def get_ner():
    return th.load_ner()


# --- Sidebar ----------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Cấu hình")
    features = st.multiselect(
        "Chọn chức năng phân tích",
        ["Cảm xúc tổng thể", "Cảm xúc theo khía cạnh", "Ý định & thực thể", "Chủ đề"],
        default=["Cảm xúc tổng thể"],
    )
    aspect_threshold = st.slider("Ngưỡng khía cạnh", 0.3, 0.99, 0.9, 0.01)
    topic_threshold = st.slider("Ngưỡng chủ đề", 0.3, 0.9, 0.5, 0.05)
    st.divider()
    st.caption("Model đang dùng (chạy local, miễn phí):")
    for task, name in th.MODELS.items():
        st.caption(f"• **{task}**: `{name}`")
    st.caption("Lần chạy đầu tiên model sẽ được tải về cache của Hugging Face.")

# --- Main -------------------------------------------------------------------
st.title("🧳 MyTravelHelper")
st.write("Trợ lý phân tích review và yêu cầu du lịch (hỗ trợ tiếng Việt và tiếng Anh).")

sample = st.selectbox("Chọn câu mẫu", ["(Tự nhập)"] + list(SAMPLES))
text = st.text_area(
    "Nhập review hoặc yêu cầu du lịch:",
    value=SAMPLES.get(sample, ""),
    height=150,
    key=f"text_{sample}",
)

if st.button("🔍 Phân tích", type="primary"):
    if not text.strip():
        st.warning("Vui lòng nhập nội dung cần phân tích.")
    elif not features:
        st.warning("Vui lòng chọn ít nhất một chức năng ở thanh bên.")
    else:
        try:
            if "Cảm xúc tổng thể" in features:
                st.subheader("Cảm xúc tổng thể")
                res = th.predict_sentiment(get_sentiment(), text)
                st.metric(
                    "Kết quả",
                    f"{EMOJI.get(res['label'], '')} {res['label']}",
                    f"độ tin cậy {res['score']:.1%}",
                )

            if "Cảm xúc theo khía cạnh" in features:
                st.subheader("Cảm xúc theo khía cạnh")
                rows = th.aspect_sentiment(
                    get_sentiment(), get_zeroshot(), text, threshold=aspect_threshold
                )
                if rows:
                    summary = th.summarize_aspects(rows)
                    cols = st.columns(min(len(summary), 4))
                    for i, s in enumerate(summary):
                        cols[i % len(cols)].metric(
                            s["aspect"], f"{EMOJI.get(s['overall'], '')} {s['overall']}",
                            f"{s['mentions']} lần nhắc"
                        )
                    with st.expander("Chi tiết từng mệnh đề"):
                        st.dataframe(pd.DataFrame(rows), use_container_width=True)
                else:
                    st.info("Không tìm thấy khía cạnh nào được nhắc tới. Thử giảm ngưỡng ở thanh bên.")

            if "Ý định & thực thể" in features:
                st.subheader("Ý định & thực thể")
                out = th.understand_request(get_zeroshot(), get_ner(), text)
                st.success(f"Ý định chính: **{out['intent']['label']}** ({out['intent']['score']:.1%})")
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Top 3 ý định**")
                    st.dataframe(pd.DataFrame(out["top_intents"]), use_container_width=True)
                with c2:
                    st.markdown("**Thực thể**")
                    if out["entities"]:
                        st.dataframe(pd.DataFrame(out["entities"]), use_container_width=True)
                    else:
                        st.write("Không tìm thấy thực thể.")
                if out["slots"]:
                    st.markdown("**Thông tin trích xuất:** " + ", ".join(f"{k}: {v}" for k, v in out["slots"].items()))

            if "Chủ đề" in features:
                st.subheader("Chủ đề được nhắc tới")
                topics = th.detect_topics(get_zeroshot(), text, threshold=topic_threshold)
                st.write(" ".join(f"`{t['label']}` ({t['score']:.0%})" for t in topics))
        except Exception as exc:  # hien thi loi than thien thay vi crash
            st.error(f"Có lỗi khi chạy model: {exc}")
