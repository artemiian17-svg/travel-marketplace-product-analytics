WITH experiment_sessions AS (
    SELECT
        COALESCE(a.variant, 'not_in_experiment') AS variant,
        s.platform_group,
        s.session_id,
        s.checkout_start,
        s.booking_completed
    FROM sessions s
    JOIN ab_assignments a ON s.session_id = a.session_id
    WHERE a.experiment_name = 'checkout_simplification'
),
aggregated AS (
    SELECT
        variant,
        platform_group,
        COUNT(*) AS sessions,
        SUM(checkout_start) AS checkout_starts,
        SUM(booking_completed) AS bookings
    FROM experiment_sessions
    GROUP BY variant, platform_group
)
SELECT
    variant,
    platform_group,
    sessions,
    checkout_starts,
    bookings,
    ROUND(checkout_starts * 1.0 / sessions, 4) AS checkout_start_rate,
    ROUND(bookings * 1.0 / sessions, 4) AS booking_rate
FROM aggregated
ORDER BY platform_group, variant;
