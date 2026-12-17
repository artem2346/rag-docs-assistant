from create_connection import create_connection, database, user, password, host, port
import psycopg2

sql_create_extension_vector = """
    CREATE EXTENSION IF NOT EXISTS vector;
"""


sql_create_documents_table = """
    CREATE TABLE IF NOT EXISTS documents(
        id SERIAL PRIMARY KEY,
        document_name TEXT,
        uploaded_at TIMESTAMP DEFAULT now()
    );
"""

sql_create_files_table = """
    CREATE TABLE IF NOT EXISTS files(
        id SERIAL PRIMARY KEY,
        document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
        file_name TEXT
    );
"""

sql_create_chunks_table = """
    CREATE TABLE IF NOT EXISTS chunks(
        id SERIAL PRIMARY KEY,
        file_id INTEGER REFERENCES files(id) ON DELETE CASCADE,
        page_num INTEGER,
        text TEXT,
        embedding vector(384)
    );
"""


def create_table(conn, create_table_sql):
    try:
        c = conn.cursor()
        c.execute(create_table_sql)
        conn.commit()
    except psycopg2.Error as ex:
        print(f"error == {ex}")
        raise


with create_connection(database, user, password, host, port) as conn:
    create_table(conn, sql_create_extension_vector)
    create_table(conn, sql_create_documents_table)
    create_table(conn, sql_create_files_table)
    create_table(conn, sql_create_chunks_table)
