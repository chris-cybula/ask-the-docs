-- Test database
-- Runs once, when the Postgres volume is first created: adds ask_the_docs_test next to the main database, so tests never touch app data.

CREATE DATABASE ask_the_docs_test;
