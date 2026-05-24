import os
from langchain_community.document_loaders import TextLoader


class DocumentLoader:

    @staticmethod
    def load_documents(data_path=None):
        """
        Load all .txt documents from the data directory.
        """

        docs = []

        # Resolve absolute path
        if data_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            data_path = os.path.join(base_dir, "data")

        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data folder not found at: {data_path}")

        try:
            for file in os.listdir(data_path):
                if file.endswith(".txt"):
                    file_path = os.path.join(data_path, file)

                    try:
                        loader = TextLoader(file_path, encoding="utf-8")
                        loaded_docs = loader.load()

                        # Add metadata
                        for doc in loaded_docs:
                            doc.metadata["source"] = file

                        docs.extend(loaded_docs)

                        # print(f"Loaded: {file}\n")
                        # print(docs)

                    except UnicodeDecodeError:
                        print(f"Skipping (encoding issue): {file}")

                    except Exception as e:
                        print(f"Failed to load {file}: {e}")

            if not docs:
                raise ValueError("No documents loaded. Check your data files.")

            print(f"\nTotal documents loaded: {len(docs)}")
            return docs

        except Exception as e:
            raise Exception(f"Error while reading input data: {e}")


if __name__ == "__main__":
    docs = DocumentLoader.load_documents()