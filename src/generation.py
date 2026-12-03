from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import ChatPromptTemplate

from src.config import GEMINI_MODEL


def get_llm():

    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        temperature=0
    )


def generate_answer(question, context):

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            """
            You are a professional document
            question-answering assistant.

            Answer questions using only the
            information provided in the context.

            Follow these instructions:

            1. Do not hallucinate.
            2. Do not use external knowledge.
            3. If the answer is unavailable,
               say that the documents do not
               contain sufficient information.
            4. Keep answers clear and structured.
            5. Cite the source document and page
               wherever possible.
            """
        ),

        (
            "human",
            """
            Context:

            {context}

            Question:

            {question}

            Provide the answer based on the context.
            """
        )

    ])

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": question
    })

    return response.content