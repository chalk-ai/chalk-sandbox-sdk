-- Commit the migration receipt and data update together so a retry applies the update once.
WITH applied AS (
    INSERT INTO migration VALUES (1) ON CONFLICT DO NOTHING RETURNING version
)
UPDATE account SET balance = balance + 5 WHERE EXISTS (SELECT 1 FROM applied);
