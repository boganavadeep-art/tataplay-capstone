-- Part A queries. Only successful recharges are counted.

-- name: q1
SELECT p.plan_name,
       SUM(r.amount_inr)                 AS total_revenue_inr,
       ROUND(AVG(r.amount_inr), 2)       AS average_recharge_inr,
       COUNT(DISTINCT r.subscriber_id)   AS distinct_subscribers
FROM recharges r
JOIN subscribers s ON s.subscriber_id = r.subscriber_id
JOIN plans p       ON p.plan_id = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;

-- name: q2
-- LEFT JOIN keeps every subscriber. The status condition stays inside ON.
SELECT s.subscriber_id, s.city, s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
       ON r.subscriber_id = s.subscriber_id AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- name: q3
WITH totals AS (
    SELECT s.city, s.subscriber_id, SUM(r.amount_inr) AS total_inr
    FROM subscribers s
    JOIN recharges r ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.city, s.subscriber_id
)
SELECT city, subscriber_id, total_inr,
       RANK()       OVER (PARTITION BY city ORDER BY total_inr DESC) AS rank_no,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total_inr DESC) AS dense_rank_no,
       ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_inr DESC, subscriber_id) AS row_no
FROM totals
ORDER BY city, row_no;

-- name: q4
SELECT subscriber_id, recharge_date, recharge_id, amount_inr,
       SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;
