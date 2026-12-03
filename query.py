from src.pipeline import run_rag


def main():

    print("\nPDF Question Answering System")

    print("Type 'exit' to stop.\n")

    while True:

        question = input("Ask a question: ")

        if question.lower() == "exit":
            break

        if not question.strip():
            continue

        try:

            result = run_rag(question)

            print("\nAnswer:")
            print(result["answer"])

            print("\nSources:")

            for source in result["sources"]:

                print(
                    f"- {source['document']} "
                    f"| Page {source['page']}"
                )

            print(
                "\nRetrieved chunks:",
                result["retrieved_chunks"]
            )

            print("\n" + "=" * 60)

        except Exception as e:

            print("Error:", str(e))


if __name__ == "__main__":
    main()