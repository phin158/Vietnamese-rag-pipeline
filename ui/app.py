import streamlit as st
import requests

# --- Config ---
API_BASE_URL = "http://localhost:5002"

st.set_page_config(
    page_title="RAG Assistant",
    page_icon="🤖",
    layout="centered",
)

st.title("🤖 Trợ lý AI (RAG System)")
st.caption("Hệ thống giải đáp thông tin tự động dựa trên tài liệu (Tiếng Việt)")

# Sidebar: chọn mode (không dùng mặc định, chỉ bật khi cần)
with st.sidebar:
    st.markdown("### ⚙️ Cấu hình")
    query_mode = st.selectbox(
        "Query Transform Mode",
        options=["none", "multi_query", "hyde"],
        index=0,
        help="none: query gốc (mặc định) | multi_query: sinh nhiều câu hỏi | hyde: sinh tài liệu giả định"
    )
    top_k = st.slider("Top K (số chunk truy xuất)", min_value=1, max_value=8, value=5)
    st.markdown("---")
    st.markdown("**Ghi chú:**")
    st.markdown("- `none`: mặc định, nhanh và ổn định")
    st.markdown("- `multi_query`: truy xuất đa chiều, tốt cho câu hỏi phức tạp")
    st.markdown("- `hyde`: sinh tài liệu giả định, tốt cho câu hỏi trừu tượng")

# Khởi tạo session state
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Chào bạn! Tôi có thể giúp gì cho bạn hôm nay?"}]

# Hiển thị lịch sử hội thoại
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Khung nhập liệu
if prompt := st.chat_input("Nhập câu hỏi của bạn... (VD: Ai là thủ tướng đầu tiên của Việt Nam?)"):
    # Thêm câu hỏi vào giao diện
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Gọi API và hiển thị kết quả
    with st.chat_message("assistant"):
        with st.spinner("Đang tìm kiếm thông tin và tổng hợp câu trả lời..."):
            try:
                resp = requests.post(
                    f"{API_BASE_URL}/api/chat",
                    json={
                        "question": prompt,
                        "query_transform_mode": query_mode,
                        "top_k": top_k,
                    },
                    timeout=120,
                )
                resp.raise_for_status()
                data = resp.json()

                answer = data.get("answer", "Xin lỗi, tôi không thể lấy được câu trả lời lúc này.")

                # Hiển thị câu trả lời
                st.markdown(answer)

                # Lưu vào lịch sử
                st.session_state.messages.append({"role": "assistant", "content": answer})

            except requests.exceptions.ConnectionError:
                st.error("❌ Không kết nối được với backend. Hãy chắc chắn server đang chạy tại `http://localhost:5002`")
            except requests.exceptions.Timeout:
                st.error("⏰ Request timeout. Backend phản hồi quá chậm.")
            except Exception as e:
                st.error(f"❌ Lỗi hệ thống: {e}")
