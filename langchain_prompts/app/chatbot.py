from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

chatModel = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.0)

messages = [
    SystemMessage(content="You are a helpful assistant")
]

print("Welcome to the chatbot! Type 'exit' or 'quit' to end the conversation.")
while True:
    user_input = input("You : ")
    if user_input.lower() in ["exit", "quit"]:
        print("Exiting chatbot. Goodbye!")
        break

    messages.append(HumanMessage(content=user_input))

    response = chatModel.invoke(messages)
    messages.append(AIMessage(content=response.content))
    print("AI  : ", response.content)

print("Chat history:")
print(messages)