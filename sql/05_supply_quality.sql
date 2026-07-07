SELECT
    country,
    category,
    COUNT(*) AS bookings,
    ROUND(AVG(gross_revenue), 2) AS avg_order_value,
    ROUND(AVG(cancelled), 4) AS cancellation_rate,
    ROUND(AVG(rating), 2) AS avg_rating,
    ROUND(SUM(gross_revenue), 2) AS gross_revenue
FROM bookings
GROUP BY country, category
HAVING bookings >= 20
ORDER BY cancellation_rate DESC, avg_rating ASC;
