from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI 

# 1. Create the chat prompt template with MessagesPlaceholder for chat history
prompt_template = ChatPromptTemplate([
    ('system', 'You are a helpful customer support Agent'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human', '{query}'),
])

# 2. Load the previous chat history using MessagesPlaceholder
chat_history = []
with open("chat_history.txt", "r") as f:
    chat_history.extend(f.readlines())


# 3. Format the prompt with the chat history and new user input
prompt = prompt_template.invoke({
    'chat_history': chat_history,
    'query': 'What is the status of my order #12345?'
})

print(prompt)