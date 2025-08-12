# db_client.py
import os
from cassandra.cluster import Cluster
from cassandra.auth import PlainTextAuthProvider
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

SECURE_CONNECT_BUNDLE_PATH = os.getenv("ASTRA_SECURE_CONNECT_BUNDLE")
ASTRA_CLIENT_ID = os.getenv("ASTRA_CLIENT_ID")
ASTRA_CLIENT_SECRET = os.getenv("ASTRA_CLIENT_SECRET")
ASTRA_KEYSPACE = os.getenv("ASTRA_KEYSPACE")

def get_cluster():
    auth_provider = PlainTextAuthProvider(
        username=ASTRA_CLIENT_ID,
        password=ASTRA_CLIENT_SECRET
    )
    cluster = Cluster(
        cloud={'secure_connect_bundle': SECURE_CONNECT_BUNDLE_PATH},
        auth_provider=auth_provider
    )
    return cluster

def insert_message(conversation_id, role, message, timestamp):
    """
    Insert a single message into the conversation_history table.
    Expected table schema:
      CREATE TABLE IF NOT EXISTS conversation_history (
          conversation_id text,
          timestamp timestamp,
          role text,
          message text,
          PRIMARY KEY (conversation_id, timestamp)
      );
    """
    cluster = get_cluster()
    session = cluster.connect(ASTRA_KEYSPACE)
    cql = "INSERT INTO conversation_history (conversation_id, timestamp, role, message) VALUES (%s, %s, %s, %s)"
    session.execute(cql, (conversation_id, timestamp, role, message))
    session.shutdown()
    cluster.shutdown()

def get_conversation_history(conversation_id, limit=5):
    """
    Retrieve the last N messages from conversation_history for the specified conversation_id.
    """
    cluster = get_cluster()
    session = cluster.connect(ASTRA_KEYSPACE)
    cql = "SELECT role, message, timestamp FROM conversation_history WHERE conversation_id = %s ORDER BY timestamp DESC LIMIT %s"
    rows = session.execute(cql, (conversation_id, limit))
    messages = list(rows)
    session.shutdown()
    cluster.shutdown()
    return messages
