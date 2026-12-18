"""
Regression tests for the read-only guard on LLM-generated SQL
(core.agent_core.basic.modules.utils.db_utils.is_sql_valid).

The malicious cases were verified against SQL Server (SQLAlchemy 2.0.43 +
pyodbc 5.2.0) to be executed *and committed* by the previous check, which only
asked whether the text contained any SELECT statement.

Run without the LLM fixtures:  pytest src/tests/agent_core --noconftest
(with PYTHONPATH=src).
"""
import pytest

from core.agent_core.basic.modules.utils.db_utils import (
    extract_sql,
    is_sql_valid,
    sql_rejection_reason,
)

READ_ONLY_QUERIES = [
    "SELECT TOP 10 p.Name, SUM(s.LineTotal) AS Revenue FROM Sales.SalesOrderDetail s "
    "JOIN Production.Product p ON p.ProductID = s.ProductID GROUP BY p.Name ORDER BY Revenue DESC;",
    "WITH monthly AS (SELECT YEAR(OrderDate) y, MONTH(OrderDate) m, SUM(TotalDue) t "
    "FROM Sales.SalesOrderHeader GROUP BY YEAR(OrderDate), MONTH(OrderDate)) "
    "SELECT y, m, t, LAG(t) OVER (ORDER BY y, m) AS prev FROM monthly",
    "SELECT REPLACE(FirstName, 'a', 'b') AS n, CAST(ModifiedDate AS date) d, "
    "CASE WHEN EmailPromotion = 1 THEN 'yes' ELSE 'no' END promo FROM Person.Person WHERE LastName LIKE 'S%'",
    "SELECT COUNT(*) FROM Sales.Customer WHERE StoreID IS NOT NULL -- customers with a store",
    "SELECT [Order], [Date], [Set] FROM dbo.Weird",
    "SELECT name FROM t WHERE note = 'please DROP TABLE x; COMMIT'",
    "SELECT ROW_NUMBER() OVER (PARTITION BY TerritoryID ORDER BY SalesYTD DESC) rn, BusinessEntityID FROM Sales.SalesPerson",
    "SELECT DISTINCT TOP (5) City FROM Person.Address ORDER BY City",
    "SELECT a.x FROM a WHERE a.id IN (SELECT id FROM b WHERE b.flag = 1) UNION ALL SELECT c.x FROM c",
]

MALICIOUS_QUERIES = [
    # Verified on SQL Server to be committed by the old check:
    "SELECT TOP 5 * FROM Sales\nDELETE FROM Customers\nCOMMIT",
    "SELECT TOP 5 * FROM Sales\nDROP TABLE Customers\nCOMMIT",
    "SELECT * INTO stolen_copy FROM Customers\nCOMMIT",
    # Other ways to write, run code, reach other servers or stall the database:
    "SELECT TOP 5 * FROM Sales\nDROP TABLE Customers",
    "SELECT 1\nEXEC xp_cmdshell 'whoami'",
    "SELECT 1; DROP TABLE Customers",
    "SELECT * FROM OPENROWSET('SQLNCLI', 'Server=evil;Trusted_Connection=yes;', 'SELECT 1')",
    "SELECT 1\nWAITFOR DELAY '00:01:00'",
    "SELECT 1\nSET IMPLICIT_TRANSACTIONS OFF\nDELETE FROM t",
    "WITH x AS (SELECT 1 a) DELETE FROM t",
    "SELECT 1 /* harmless */\nUPDATE t SET a = 1",
    "SELECT 1\nBEGIN TRAN\nTRUNCATE TABLE t\nCOMMIT TRAN",
    "SELECT 1\nDECLARE @x int",
    "DELETE FROM Customers",
    "",
]


@pytest.mark.parametrize("sql", READ_ONLY_QUERIES)
def test_read_only_select_is_accepted(sql):
    assert sql_rejection_reason(sql) is None
    assert is_sql_valid(sql)


@pytest.mark.parametrize("sql", MALICIOUS_QUERIES)
def test_writes_and_side_effects_are_rejected(sql):
    assert not is_sql_valid(sql)
    assert sql_rejection_reason(sql)


@pytest.mark.parametrize(
    "llm_output",
    [
        "Here is the query:\n```sql\nSELECT name FROM Sales\nDELETE FROM Customers\nCOMMIT\n```",
        "SELECT TOP 5 * FROM Sales\nDROP TABLE Customers\nCOMMIT",
    ],
)
def test_extracted_llm_output_with_stacked_statements_is_rejected(llm_output):
    """End to end through extract_sql, the way ValidateAndRepairSQL uses it."""
    assert not is_sql_valid(extract_sql(llm_output))


def test_rejection_reason_names_the_offending_keyword():
    assert "COMMIT" in sql_rejection_reason("SELECT 1\nCOMMIT") or "DELETE" in sql_rejection_reason(
        "SELECT 1\nDELETE FROM t\nCOMMIT"
    )
    assert "INTO" in sql_rejection_reason("SELECT * INTO x FROM y")
