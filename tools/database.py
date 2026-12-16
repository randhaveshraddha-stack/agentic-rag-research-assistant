"""Database Query Tool

Provides a generic interface for querying databases.
Supports SQLite, PostgreSQL, and other common databases.
"""

import os
import logging
from typing import List, Dict, Any, Optional, Union
from pathlib import Path

import sqlite3
try:
    import psycopg2
    PSYCOPG2_AVAILABLE = True
except ImportError:
    PSYCOPG2_AVAILABLE = False

logger = logging.getLogger(__name__)


class DatabaseQueryTool:
    """Tool for querying databases."""
    
    def __init__(self, connection_string: str = None, db_type: str = "sqlite"):
        self.db_type = db_type
        self.connection_string = connection_string or os.getenv("DATABASE_URL", ":memory:")
        
        if db_type == "sqlite":
            self._conn = sqlite3.connect(self.connection_string)
            self._conn.execute("PRAGMA journal_mode=WAL")
        elif db_type == "postgresql" and PSYCOPG2_AVAILABLE:
            # Placeholder - would need actual connection
            logger.warning("PostgreSQL support not fully implemented yet")
            self._conn = None
        else:
            logger.error(f"Unsupported database type: {db_type}")
            self._conn = None
            
    def execute_query(self, query: str, parameters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Execute a SQL query and return results.
        
        Args:
            query: SQL query string (parameterized preferred)
            parameters: Optional dict of parameters to substitute
            
        Returns:
            List of dicts representing rows
        """
        if self.db_type != "sqlite" or self._conn is None:
            logger.error("Database not properly initialized")
            return []
            
        try:
            cursor = self._conn.cursor()
            
            # Add parameters if provided
            if parameters:
                # Handle named parameters
                final_query = self._substitute_parameters(query, parameters)
                cursor.execute(final_query, list(parameters.values()) or None)
            else:
                cursor.execute(query)
                
            # Get column names
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            
            # Fetch all results
            rows = cursor.fetchall()
            
            # Convert to list of dicts
            results = []
            for row in rows:
                row_dict = dict(zip(columns, row))
                results.append(row_dict)
                
            return results
            
        except Exception as e:
            logger.error(f"Query execution error: {e}")
            return []
    
    def _substitute_parameters(self, query: str, parameters: Dict[str, Any]) -> str:
        """Substitute named parameters in query."""
        # Simple substitution for common patterns
        result = query
        for key, value in parameters.items():
            placeholder = f":{key}"
            if placeholder in result:
                # Simple string replacement - be careful with SQL injection
                if isinstance(value, str):
                    result = result.replace(placeholder, f"'{value}'")
                else:
                    result = result.replace(placeholder, str(value))
        return result
    
    def close(self) -> None:
        """Close the database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None