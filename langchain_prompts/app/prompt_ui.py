from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate, load_prompt
from dotenv import load_dotenv
import streamlit as st

# Load environment variables
load_dotenv()

# Initialize model
chatModel = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.0)

# UI
st.header("Research Assistant")

paper_input = st.selectbox(
    "Select Research Paper Name",
    [
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs on Image Synthesis",
    ],
)

style_input = st.selectbox(
    "Select Explanation Style",
    ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"],
)

length_input = st.selectbox(
    "Select Explanation Length",
    ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"],
)

# # Define prompt template
# promptTemplate = PromptTemplate(
#     template="""Please summarize the research paper titled "{paper_input}" with the following specifications:
#     Explanation Style: {style_input}
#     Explanation Length: {length_input}

#     1. Mathematical Details:
#        - Include relevant mathematical equations if present in the paper.
#        - Explain the mathematical concepts using simple, intuitive code snippets where applicable.

#     2. Analogies:
#        - Use relatable analogies to simplify complex ideas.

#     If certain information is not available in the paper, respond with: "Insufficient information available" instead of guessing.

#     Ensure the summary is clear, accurate, and aligned with the provided style and length.""",
#     input_variables=["paper_input", "style_input", "length_input"],
#     validate_template=True
# )

template = load_prompt("template.json")

# Only run on button click
if st.button("Summarize"):
    with st.spinner("Generating summary..."):
        try:

            # prompt = template.invoke({
            #     "paper_input": paper_input,
            #     "style_input": style_input,
            #     "length_input": length_input,
            # })
            # response = chatModel.invoke(prompt)

            # This things can be effectively done by using the chains
            chain = template | chatModel

            response = chain.invoke({
                "paper_input": paper_input,
                "style_input": style_input,
                "length_input": length_input,
            })

            st.success("Done!")
            st.write(response.content)
        except Exception as e:
            st.error(f"Something went wrong: {e}")