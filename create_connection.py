from contextlib import contextmanager
import os
from dotenv import load_dotenv
import psycopg2

load_dotenv()
password = os.getenv("DATABASE_PASSWORD")

database = "postgres"
port = 5433
host = "localhost"
user = "postgres"


@contextmanager
def create_connection(database, user, password, host, port):
    try:
        conn = psycopg2.connect(
            dbname=database,
            user=user,
            password=password,
            host=host,
            port=port,
        )
        yield conn
    except Exception as ex:
        conn.rollback()
        raise Exception(f"=={ex}")
    finally:
        conn.close()
