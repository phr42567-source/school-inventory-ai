
import streamlit as st
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

# ==================================
# 1. 웹페이지 기본 설정
# ==================================

st.set_page_config(
    page_title="학교 창고 물품 검색",
    page_icon="📦",
    layout="centered"
)

# ==================================
# 2. 페이지 제목
# ==================================

st.title("📦 학교 창고 물품 검색")

st.write(
    "찾고 싶은 물품의 이름이나 용도를 입력해 주세요."
)

st.divider()

# ==================================
# 3. AI 모델 불러오기
# ==================================

@st.cache_resource
def load_model():

    model = SentenceTransformer(
        "intfloat/multilingual-e5-small"
    )

    return model

# ==================================
# 4. 물품 데이터 불러오기
# ==================================

@st.cache_data
def load_data():

    df = pd.read_pickle("items.pkl")

    embeddings = np.load("embeddings.npy")

    return df, embeddings

# 모델과 데이터 불러오기
with st.spinner("AI 검색 시스템을 준비하고 있습니다..."):

    model = load_model()

    df, embeddings = load_data()

# ==================================
# 5. 검색창
# ==================================

query = st.text_input(
    "어떤 물품을 찾으시나요?",
    placeholder="예: 축제 포스터를 붙일 때 사용하는 물건"
)

search_button = st.button(
    "🔍 물품 검색",
    type="primary",
    use_container_width=True
)

# ==================================
# 6. AI 검색 기능
# ==================================

if search_button:

    if not query.strip():

        st.warning("검색어를 입력해 주세요.")

    else:

        with st.spinner("관련 물품을 검색하고 있습니다..."):

            # 검색어를 벡터로 변환
            query_embedding = model.encode(
                "query: " + query,
                normalize_embeddings=True
            )

            # 물품별 유사도 계산
            similarities = embeddings @ query_embedding

            # 상위 5개 검색 결과
            top_indices = np.argsort(similarities)[::-1][:5]

        # ==================================
        # 7. 검색 결과 출력
        # ==================================

        st.subheader("검색 결과")

        st.caption(
            f"'{query}'에 대한 관련 물품 {len(top_indices)}개"
        )

        for rank, i in enumerate(top_indices, start=1):

            item = df.iloc[i]

            with st.container(border=True):

                st.markdown(
                    f"### {rank}. {item['물품명']}"
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.write("**분류**")

                    st.write(item["분류"] or "정보 없음")

                    st.write("**수량**")

                    st.write(
                        item["수량"]
                        if str(item["수량"]).strip()
                        else "정보 없음"
                    )

                with col2:

                    st.write("**보관 위치**")

                    st.write(
                        item["보관위치"] or "정보 없음"
                    )

                    st.write("**대여 가능 여부**")

                    st.write(
                        item["대여 가능 여부"] or "정보 없음"
                    )

                st.write("**용도**")

                st.write(item["용도"] or "정보 없음")

                st.caption(
                    f"의미 유사도: {similarities[i]:.3f}"
                )

# ==================================
# 8. 페이지 하단
# ==================================

st.divider()

st.caption(
    "학교 창고 물품의 효율적인 관리와 검색을 위한 AI 시스템"
)
