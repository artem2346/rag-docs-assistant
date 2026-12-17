from pathlib import Path
import re
import pymupdf4llm
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

segments = []
file_name = []
list_of_txt_chunks = []
list_of_pdf_chunks = []
directory = Path("knowledge_base_en/docs/")
is_empty = False


def parse_directory(path):
    if not path.exists():
        print(f"this path -{path} dont exists")
        return

    if path.is_dir():

        for i in path.iterdir():
            if i.is_file():
                if i.suffix not in (".txt", ".pdf"):
                    continue
                file_name.append(i.name)
            else:
                parse_directory(i)
    else:
        if path.suffix != ".txt":
            print(f"file {path.name} must have suffix .txt")
            return
        file_name.append(path.name)


def txt_reader(files_name):
    for i in files_name:
        path = Path(f"knowledge_base_en/docs/{i}")
        if path.suffix != ".txt":
            continue
        with open(path) as fh:
            for j in fh.readlines():
                if not j.strip():
                    continue

                j = j.split()
                filtered_text = " ".join(j)
                segments.append(filtered_text)

            title = segments.pop(0)
            instructions_from_file = " ".join(segments)
            instructions_from_file = title + "\n" + instructions_from_file
            segments.clear()
            tokens = model.tokenizer.tokenize(instructions_from_file)
            if len(tokens) > 256:
                print("file a lot of tokens,must be less than or equal to 256")
                raise
            embeddings = model.encode(instructions_from_file)
            list_of_txt_chunks.append(
                {
                    "page": None,
                    "text": instructions_from_file,
                    "file": i,
                    "emb_vector": embeddings,
                }
            )


def pdf_reader(files_name):
    for j in files_name:
        path = Path(f"knowledge_base_en/docs/{j}")
        if path.suffix != ".pdf":
            continue

        md = pymupdf4llm.to_markdown(path, page_chunks=True)
        for i in range(len(md)):
            chunk_page = md[i].get("metadata", {}).get("page_number", {})
            chunk_text = md[i].get("text", {})
            chunk_text_formated = chunk_text.replace("*", "")
            chunk_text_formated = re.sub(r"\n{2,}", "\n", chunk_text_formated)
            chunk_text_formated = re.sub(r" +\n", "\n", chunk_text_formated)
            splited_parts_per_chunk = chunk_text_formated.split(".")
            splited_parts_per_chunk.pop(-1)
            formated_text = ".".join(splited_parts_per_chunk)
            tokens = model.tokenizer.tokenize(formated_text)
            if len(tokens) > 256:
                print("file a lot of tokens,must be less than or equal to 256")
                raise

            embeddings = model.encode(formated_text)
            list_of_pdf_chunks.append(
                {
                    "page": chunk_page,
                    "text": formated_text,
                    "file": j,
                    "emb_vector": embeddings,
                }
            )
    return list_of_pdf_chunks


parse_directory(directory)
txt_reader(file_name)
pdf_reader(file_name)
list_of_all_chunks = [*list_of_txt_chunks, *list_of_pdf_chunks]
# print(len(list_of_pdf_chunks))
# print(len(list_of_txt_chunks))
# print(f"====all==={len(list_of_all_chunks)}")


# python3 test.py
