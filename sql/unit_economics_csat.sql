-- Аналитическая витрина заказов, воронки доставки, юнит-экономики и CSAT
-- Диалект: DuckDB SQL (для PostgreSQL заменить ARG_MAX / DATE_DIFF на DISTINCT ON и разность дат)

WITH order_items_agg AS (
    SELECT
        oi.order_id,
        COUNT(*) AS items_cnt,
        SUM(oi.price) AS items_gmv,
        SUM(oi.freight_value) AS freight_total,
        ARG_MAX(p.product_category_name, oi.price) AS primary_category_pt,
        AVG(p.product_weight_g) AS avg_weight_g,
        AVG(p.product_photos_qty) AS avg_photos_qty,
        ARG_MAX(s.seller_state, oi.price) AS seller_state
    FROM olist_order_items oi
    LEFT JOIN olist_products p ON oi.product_id = p.product_id
    LEFT JOIN olist_sellers s ON oi.seller_id = s.seller_id
    GROUP BY oi.order_id
),
payments_agg AS (
    SELECT
        order_id,
        SUM(payment_value) AS payment_total,
        MAX(payment_installments) AS max_installments,
        COUNT(*) AS payment_parts,
        ARG_MAX(payment_type, payment_value) AS primary_payment_type
    FROM olist_order_payments
    GROUP BY order_id
),
reviews_dedup AS (
    -- Оставляем последний отзыв по каждому заказу (защита от дублей review_id)
    SELECT
        order_id,
        review_score,
        ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY review_creation_date DESC, review_answer_timestamp DESC, review_id DESC) AS rn
    FROM olist_order_reviews
    WHERE review_score IS NOT NULL
),
orders_mart AS (
    SELECT
        o.order_id,
        c.customer_unique_id,
        c.customer_state,
        o.order_status,
        CAST(o.order_purchase_timestamp AS TIMESTAMP) AS purchase_ts,
        CAST(o.order_approved_at AS TIMESTAMP) AS approved_ts,
        CAST(o.order_delivered_carrier_date AS TIMESTAMP) AS carrier_ts,
        CAST(o.order_delivered_customer_date AS TIMESTAMP) AS delivered_ts,
        CAST(o.order_estimated_delivery_date AS TIMESTAMP) AS estimated_ts,
        COALESCE(ia.items_cnt, 0) AS items_cnt,
        COALESCE(ia.items_gmv, 0.0) AS items_gmv,
        COALESCE(ia.freight_total, 0.0) AS freight_total,
        COALESCE(pa.payment_total, 0.0) AS payment_total,
        COALESCE(pa.max_installments, 1) AS max_installments,
        pa.primary_payment_type,
        COALESCE(tr.product_category_name_english, ia.primary_category_pt, 'unknown') AS category_en,
        ia.avg_weight_g,
        ia.avg_photos_qty,
        ia.seller_state,
        CASE WHEN c.customer_state = ia.seller_state THEN 1 ELSE 0 END AS same_state_flag,
        rd.review_score,
        CASE
            WHEN o.order_delivered_customer_date IS NOT NULL AND o.order_estimated_delivery_date IS NOT NULL
            THEN DATE_DIFF('day', CAST(o.order_estimated_delivery_date AS TIMESTAMP), CAST(o.order_delivered_customer_date AS TIMESTAMP))
            ELSE NULL
        END AS delivery_delay_days,
        CASE
            WHEN o.order_delivered_customer_date IS NOT NULL
            THEN DATE_DIFF('day', CAST(o.order_purchase_timestamp AS TIMESTAMP), CAST(o.order_delivered_customer_date AS TIMESTAMP))
            ELSE NULL
        END AS delivery_lead_days
    FROM olist_orders o
    JOIN olist_customers c ON o.customer_id = c.customer_id
    LEFT JOIN order_items_agg ia ON o.order_id = ia.order_id
    LEFT JOIN payments_agg pa ON o.order_id = pa.order_id
    LEFT JOIN product_category_translation tr ON ia.primary_category_pt = tr.product_category_name
    LEFT JOIN reviews_dedup rd ON o.order_id = rd.order_id AND rd.rn = 1
)
SELECT * FROM orders_mart;
