# Generation
from langchain_google_genai import ChatGoogleGenerativeAI
from Retirve import retrive
from dotenv import load_dotenv
load_dotenv()

def bot(querry):
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    print(model.invoke(querry).content)


def main():
    querry = "give me the list of students?"
    retrived_content = retrive(querry)
    print("content retrived")
    queery_with_context = f'''you are ai assistant   this is the context that is recieved {retrived_content}
                            this is your querry you need to answer{querry}'''

    bot(queery_with_context)

if __name__ == "__main__":
    main()
