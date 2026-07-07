WITH session_metrics AS (
    SELECT
        channel,
        COUNT(*) AS sessions,
        SUM(booking_completed) AS bookings,
        SUM(COALESCE(gross_revenue, 0)) AS gross_revenue
    FROM sessions
    GROUP BY channel
),
spend AS (
    SELECT
        channel,
        SUM(spend) AS marketing_spend
    FROM marketing_spend
    GROUP BY channel
)
SELECT
    s.channel,
    s.sessions,
    s.bookings,
    ROUND(s.bookings * 1.0 / s.sessions, 4) AS booking_rate,
    ROUND(s.gross_revenue, 2) AS gross_revenue,
    ROUND(COALESCE(sp.marketing_spend, 0), 2) AS marketing_spend,
    ROUND(CASE WHEN COALESCE(sp.marketing_spend, 0) > 0 THEN s.gross_revenue / sp.marketing_spend ELSE NULL END, 2) AS roas,
    ROUND(CASE WHEN s.bookings > 0 THEN COALESCE(sp.marketing_spend, 0) / s.bookings ELSE NULL END, 2) AS cost_per_booking
FROM session_metrics s
LEFT JOIN spend sp ON s.channel = sp.channel
ORDER BY gross_revenue DESC;
