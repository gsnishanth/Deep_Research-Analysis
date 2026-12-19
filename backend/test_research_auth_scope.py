import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from fastapi import BackgroundTasks, HTTPException

from app.api import research
from app.models.research import ResearchRequest


class FakeCursor:
    def __init__(self, documents):
        self.documents = documents

    def sort(self, key, direction):
        self.documents.sort(key=lambda document: document.get(key), reverse=direction < 0)
        return self

    def limit(self, value):
        self.documents = self.documents[:value]
        return self

    def __aiter__(self):
        self.index = 0
        return self

    async def __anext__(self):
        if self.index >= len(self.documents):
            raise StopAsyncIteration
        document = self.documents[self.index]
        self.index += 1
        return document


class FakeCollection:
    def __init__(self):
        self.documents = []
        self.last_query = None

    def find(self, query, _projection=None):
        self.last_query = query
        documents = [
            document.copy()
            for document in self.documents
            if all(document.get(key) == value for key, value in query.items())
        ]
        return FakeCursor(documents)

    async def find_one(self, query):
        self.last_query = query
        return next(
            (
                document.copy()
                for document in self.documents
                if all(document.get(key) == value for key, value in query.items())
            ),
            None,
        )

    async def insert_one(self, document):
        self.documents.append(document.copy())

    async def delete_one(self, query):
        self.last_query = query
        for index, document in enumerate(self.documents):
            if all(document.get(key) == value for key, value in query.items()):
                del self.documents[index]
                return type("DeleteResult", (), {"deleted_count": 1})()
        return type("DeleteResult", (), {"deleted_count": 0})()


class FakeDatabase:
    def __init__(self):
        self.tasks = FakeCollection()

    def __getitem__(self, _name):
        return self.tasks


class ResearchTaskOwnershipTests(unittest.IsolatedAsyncioTestCase):
    async def test_history_creation_read_and_delete_are_scoped_to_user(self):
        database = FakeDatabase()
        now = datetime.now(timezone.utc)
        database.tasks.documents.extend([
            {
                "_id": "other-task",
                "owner_email": "other@example.org",
                "topic": "Private topic",
                "status": "completed",
                "created_at": now,
            },
        ])
        user = {"email": "alice@example.org"}

        with patch.object(research, "get_database", return_value=database):
            created = await research.create_research_task(
                ResearchRequest(topic="My research", mode="quick"),
                BackgroundTasks(),
                user,
            )
            self.assertEqual(
                next(doc for doc in database.tasks.documents if doc["_id"] == created.id)["owner_email"],
                "alice@example.org",
            )

            tasks = await research.list_research_tasks(user=user)
            self.assertEqual([task["id"] for task in tasks], [created.id])
            self.assertEqual(database.tasks.last_query, {"owner_email": "alice@example.org"})

            own_task = await research.get_research_status(created.id, user)
            self.assertEqual(own_task["id"], created.id)
            with self.assertRaises(HTTPException) as read_other:
                await research.get_research_status("other-task", user)
            self.assertEqual(read_other.exception.status_code, 404)

            with self.assertRaises(HTTPException) as delete_other:
                await research.delete_research_task("other-task", user)
            self.assertEqual(delete_other.exception.status_code, 404)
            self.assertEqual(database.tasks.last_query["owner_email"], "alice@example.org")


if __name__ == "__main__":
    unittest.main()
