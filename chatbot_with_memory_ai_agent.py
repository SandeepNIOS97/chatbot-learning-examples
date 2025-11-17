from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

# Load AI model from Ollama
llm = OllamaLLM(model="mistral")

# Initialize chat message history
chat_history = ChatMessageHistory()

# Define a prompt template that includes chat history
prompt_template = PromptTemplate(
    input_variables=["history", "question"],
    template="Previous conversation: {history}\nUser: {question}\nAI:"
)

#Function to run AI chat with memory
def run_chain(question):
    #Retrieve chat history as a string
    history_str = "\n".join([f"{msg.type.capitalize()}: {msg.content}" for msg in chat_history.messages])

    #Run the AI response generation
    response = llm.invoke(prompt_template.format(history=history_str, question=question))

#Store user question and AI response in chat history
    chat_history.add_user_message(question)
    chat_history.add_ai_message(response)
    return response

#Interactive CLI Chatbot
print("\n AI Chatbot with Memory! Ask me anything.")
print("\n Type 'exit' to stop the conversation.")

while True:
    user_input = input("\n You:")
    if user_input.lower() == 'exit':
        print("Goodbye!")
        break
    
    ai_response = run_chain(user_input)
    print("\n AI:", ai_response)