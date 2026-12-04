# Test safety errors
# Raised when a test tries a real AI provider call or uses the database without asking for the test database.


class RealAiCallBlockedError(RuntimeError):
    pass


class DatabaseNotRequestedError(RuntimeError):
    pass
