import streamlit as st


st.sidebar.selectbox("Choose a model", ["GPT-4", "Claude", "Gemini"])
st.sidebar.slider("Temperature", 0.0, 1.0, 0.7)


with st.container():
    st.write("Text inside the container")
    st.button("A button inside the container")

header = st.container(border=True)
st.write("This runs first but appears second.")
header.write("This runs second but appears first.")