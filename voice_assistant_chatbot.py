import speech_recognition as sr
import pyttsx3
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

# Load AI model from Ollama
llm = OllamaLLM(model="mistral")

# Initialize chat message history
chat_history = ChatMessageHistory()

# Initialize speech recognition and text-to-speech engines
engine = pyttsx3.init()
engine.setProperty("rate", 160)  # Set speaking rate

recognizer = sr.Recognizer()

# Function to speak
def speak(text):
    engine.say(text)
    engine.runAndWait()

# Function to listen
def listen():
    with sr.Microphone() as source:
        print("Listening...")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)
        try:
            text = recognizer.recognize_google(audio)
            print(f"You said: {text}")
            return text.lower()
        except sr.UnknownValueError:
            print("Sorry, I did not understand that.")
            return None
        except sr.RequestError:
            print("Could not request results; check your network connection.")
            return None

# AI Chat Prompt
prompt_template = PromptTemplate(
    input_variables=["history", "question"],
    template="Previous conversation: {history}\nUser: {question}\nAI:"
)

# Function to Process AI response with memory
def run_chain(question):
    # Retrieve chat history as a string
    history_str = "\n".join([f"{msg.type.capitalize()}: {msg.content}" for msg in chat_history.messages])

    # Run the AI response generation
    response = llm.invoke(prompt_template.format(history=history_str, question=question))

    # Store user question and AI response in chat history
    chat_history.add_user_message(question)
    chat_history.add_ai_message(response)
    return response

# Main Loop
speak("Welcome to your voice assistant AI chatbot! You can start speaking now. Say 'exit' to stop.")
while True:
    user_input = listen()
    if user_input:
        if 'exit' in user_input:
            speak("Goodbye!")
            break
        
        ai_response = run_chain(user_input)
        print(f"AI Response: {ai_response}")
        speak(ai_response)