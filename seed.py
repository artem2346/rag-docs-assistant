from create_connection import create_connection, database, user, password, host, port
from data_parser import directory, file_name
from data_parser import list_of_all_chunks
from psycopg2.extras import execute_values
import psycopg2
from pgvector.psycopg2 import register_vector

sql_insert_to_table_document = """
    INSERT INTO documents (document_name) VALUES(%s) RETURNING id;
"""

sql_insert_files_table = """
    INSERT INTO files (document_id,file_name) VALUES %s RETURNING id,file_name;
"""
sql_insert_chunks_table = """
    INSERT INTO chunks (file_id,page_num,text,embedding) VALUES (%s,%s,%s,%s);
"""


with create_connection(database, user, password, host, port) as conn:
    try:
        c = conn.cursor()
        register_vector(conn)
        c.execute(sql_insert_to_table_document, (directory.name,))
        id_in_doc = c.fetchone()[0]
        params_in_file_table = [(id_in_doc, name) for name in file_name]
        file_values = execute_values(
            c, sql_insert_files_table, params_in_file_table, fetch=True
        )

        for i in file_values:
            id_file, name_file = i
            for j in list_of_all_chunks:
                if name_file == j.get("file", {}) and j.get("file", {}) != {}:
                    c.execute(
                        sql_insert_chunks_table,
                        (
                            id_file,
                            j.get("page"),
                            j.get("text"),
                            j.get("emb_vector"),
                        ),
                    )
                else:
                    continue

        conn.commit()
    except psycopg2.Error as ex:
        print(f"error == {ex}")
        raise
