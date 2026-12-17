import json
import os
from openai import OpenAI
from dotenv import load_dotenv
import openai
from typing import Optional
from pydantic import BaseModel, Field, ValidationError
from sentence_transformers import SentenceTransformer
from create_connection import create_connection, database, user, password, host, port
from pgvector.psycopg2 import register_vector
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
)

load_dotenv()

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com"
)


class Item(BaseModel):
    file_id: int = Field(..., description="file id")
    page_number: Optional[int] = Field(
        None,
        description="Page number where the information was found. Null for txt files, which have no page numbers.",
        ge=1,
    )


class Tech_struct_answ(BaseModel):
    answer: str = Field(..., description="Text answer")
    source: list[Item]
    confidence: float = Field(..., le=1.00, ge=0.00)


sql_similarity_vectors = """SELECT text,page_num,file_id,file_name,embedding <=> %s AS DISTANCE FROM chunks INNER JOIN files ON files.id = chunks.file_id ORDER BY DISTANCE LIMIT 5"""
sql_select_file_name = """SELECT file_name FROM files WHERE id = %s"""


schema = json.dumps(Tech_struct_answ.model_json_schema(), ensure_ascii=False)


system_prompt = (
    "You are a document assistant.\n"
    "Answer strictly based on the context provided.\n"
    "If the information is not present, respond with "
    "'I cannot answer based on the provided context' in field answer "
    "and in field source [] and write your confidence about this.\n\n"
    f"Return your analysis as a JSON object matching the following schema:\n{schema}."
)


# def input_error(func):
#     def inner(*args, **kwargs):
#         try:
#             return func(*args, **kwargs)
#         except ValueError:
#             return "Give me name and phone please"
#         except KeyError:
#             return "this contact not in dictionary"
#         except IndexError:
#             return "Give me name please"

#     return inner


while True:
    input_comand = input("Enter command: ").strip()
    if not input_comand:
        print("write comand please")
        continue

    if input_comand.lower() in ["exit", "close"]:
        print("goodbye")
        break

    embeddings_input_question = model.encode(input_comand)

    with create_connection(database, user, password, host, port) as conn:
        c = conn.cursor()
        register_vector(conn)
        c.execute(sql_similarity_vectors, (embeddings_input_question,))
        result = c.fetchall()

    blocks = []
    allowed_sources = {}
    for text, page, source_id, file_name, _score in result:
        allowed_sources[(source_id, page)] = file_name
        blocks.append(f"Context from {source_id},page: {page}\n{text}")

    find_chanks_database = "\n\n".join(blocks)

    augmented_prompt = f"Context: {find_chanks_database}\n\nQuestion: {input_comand}"

    message = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": augmented_prompt},
    ]
    # print(augmented_prompt)
    try:
        response = client.chat.completions.create(
            model="deepseek-v4-pro",
            messages=message,
            reasoning_effort="low",
            response_format={"type": "json_object"},
            extra_body={"thinking": {"type": "enabled"}},
        )
        answ = response.choices[0].message.content
        validate_pydantic_obj = Tech_struct_answ.model_validate_json(answ)
        # chunk_source_data = (
        #     validate_pydantic_obj.source["file_id"],
        #     validate_pydantic_obj.source["page_number"],
        # )
        # if chunk_source_data in allowed_sources.keys():
        #     pass
        print(allowed_sources)
        print(answ)
        # if validate_pydantic_obj.source:
        #     validate_pydantic_obj_file_id = validate_pydantic_obj.source[0].file_id
        #     # To reduce the risk of hallucinations

        #     with create_connection(database, user, password, host, port) as conn:
        #         c = conn.cursor()
        #         register_vector(conn)
        #         c.execute(sql_select_file_name, (validate_pydantic_obj_file_id,))
        #         result = c.fetchone()

        #     answ_dict = json.loads(answ)
        #     if result is None:
        #         answ_dict["source"][0]["file_id"] = "file dont exist"
        #     else:
        #         answ_dict["source"][0]["file_id"] = result[0]
        #     answer_to_user = json.dumps(answ_dict, ensure_ascii=False, indent=4)
        #     print(f"answer_to_user: {answer_to_user}")
        # else:
        #     print(answ)

    except ValidationError as e:
        print(f"LLM has bad answer: {e}")
        continue
    except openai.APIConnectionError as e:
        print(f"Failed to connect to OpenAI API: {e}")
    except openai.RateLimitError as e:
        print(f"OpenAI API request exceeded rate limit: {e}")
    except openai.NotFoundError as e:
        print(f"Model didn't find: {e}")
    except openai.BadRequestError as e:
        print(f"error in request: {e}")
    except openai.APIError as e:
        print(f"OpenAI API returned an API Error: {e}")


# ліміт по токенам в чанксі в енкодер модель
