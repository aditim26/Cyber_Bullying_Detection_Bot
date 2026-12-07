import streamlit as st
import cyber as cy

st.markdown("<h2 style='text-align: center; color: black;'>Enter text to check if its a bully or not </h2>", unsafe_allow_html=True)
message = st.text_input("Enter message here: ","")
if(st.button('Submit')):
    result=message.title()
    resp = cy.custom_input_prediction(result)
    st.success(resp)