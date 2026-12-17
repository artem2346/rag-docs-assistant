from sentence_transformers import SentenceTransformer
from create_connection import create_connection
from create_connection import create_connection, database, user, password, host, port
from pgvector.psycopg2 import register_vector

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
##dense vectors search поки(подумати над гібридним пошуком)


input_comand = input("Enter command: ").strip().lower()
embeddings_input_question = model.encode(input_comand)


sql_similarity_vectors = """SELECT text,page_num,file_name,embedding <=> %s AS DISTANCE FROM chunks INNER JOIN files ON files.id = chunks.file_id ORDER BY DISTANCE LIMIT 5"""

with create_connection(database, user, password, host, port) as conn:
    c = conn.cursor()
    register_vector(conn)
    c.execute(sql_similarity_vectors, (embeddings_input_question,))
    result = c.fetchall()
    print(result)
