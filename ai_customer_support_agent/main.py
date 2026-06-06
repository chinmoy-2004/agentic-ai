from dotenv import load_dotenv

load_dotenv()

from core import app

if __name__ == "__main__":
    print("Hello from customer support Agent")
    print(app.invoke(input={"query": "i forgot my password and i am not able to login into my account"}))