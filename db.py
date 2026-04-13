from sqlalchemy import create_engine, Column, String, Text, DateTime
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import declarative_base, sessionmaker
import uuid
from datetime import datetime
from dotenv import load_dotenv
import os
load_dotenv()
# Connection string for your local PostgreSQL instance
# Change user, password, and dbname to match your local setup
DATABASE_URL = os.getenv("DATABASE_URL","")


engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Document(Base):
    __tablename__ = "documents"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    filename = Column(String, index=True)
    summary = Column(Text)
    tags = Column(JSONB) # Efficient filtering
    created_at = Column(DateTime, default=datetime.utcnow)

# Create the table in the database
def init_db():
    Base.metadata.create_all(bind=engine)
    print("PostgreSQL tables created successfully.")

if __name__ == "__main__":
    init_db()