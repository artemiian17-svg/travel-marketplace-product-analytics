WITH weeks(week_number) AS (
    VALUES (0), (1), (2), (3), (4), (5), (6)
),
cohort_users AS (
    SELECT
        user_id,
        DATE(signup_date, '-' || ((CAST(strftime('%w', signup_date) AS INTEGER) + 6) % 7) || ' days') AS cohort_week
    FROM users
),
active_weeks AS (
    SELECT DISTINCT
        user_id,
        DATE(session_date, '-' || ((CAST(strftime('%w', session_date) AS INTEGER) + 6) % 7) || ' days') AS active_week
    FROM sessions
),
max_observed_week AS (
    SELECT MAX(active_week) AS max_week
    FROM active_weeks
),
cohort_activity AS (
    SELECT
        c.cohort_week,
        CAST((julianday(a.active_week) - julianday(c.cohort_week)) / 7 AS INTEGER) AS week_number,
        COUNT(DISTINCT a.user_id) AS active_users
    FROM cohort_users c
    JOIN active_weeks a ON c.user_id = a.user_id
    WHERE a.active_week >= c.cohort_week
    GROUP BY c.cohort_week, week_number
),
cohort_sizes AS (
    SELECT
        cohort_week,
        COUNT(*) AS cohort_size
    FROM cohort_users
    GROUP BY cohort_week
)
SELECT
    s.cohort_week,
    w.week_number,
    s.cohort_size,
    CASE
        WHEN w.week_number = 0 THEN s.cohort_size
        ELSE COALESCE(a.active_users, 0)
    END AS active_users,
    ROUND(
        CASE
            WHEN w.week_number = 0 THEN 1.0
            ELSE COALESCE(a.active_users, 0) * 1.0 / s.cohort_size
        END,
        4
    ) AS retention_rate
FROM cohort_sizes s
CROSS JOIN weeks w
JOIN max_observed_week m
LEFT JOIN cohort_activity a
    ON s.cohort_week = a.cohort_week
    AND w.week_number = a.week_number
WHERE DATE(s.cohort_week, '+' || (w.week_number * 7) || ' days') <= m.max_week
ORDER BY s.cohort_week, w.week_number;
