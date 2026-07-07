WITH funnel AS (
    SELECT
        platform_group,
        COUNT(*) AS sessions,
        SUM(searched) AS searches,
        SUM(viewed_tour) AS tour_views,
        SUM(checkout_start) AS checkout_starts,
        SUM(booking_completed) AS bookings
    FROM sessions
    GROUP BY platform_group
)
SELECT
    platform_group,
    sessions,
    ROUND(searches * 1.0 / sessions, 4) AS search_rate,
    ROUND(tour_views * 1.0 / sessions, 4) AS tour_view_rate,
    ROUND(checkout_starts * 1.0 / NULLIF(tour_views, 0), 4) AS view_to_checkout_rate,
    ROUND(bookings * 1.0 / NULLIF(checkout_starts, 0), 4) AS checkout_to_booking_rate,
    ROUND(bookings * 1.0 / sessions, 4) AS session_to_booking_rate
FROM funnel
ORDER BY session_to_booking_rate DESC;
