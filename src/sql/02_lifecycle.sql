-- Materialize the member_lifecycle table in SQLite
DROP TABLE IF EXISTS member_lifecycle;

CREATE TABLE member_lifecycle AS
SELECT
    member_id,
    lifetime,
    contract_period,
    month_to_end_contract,
    avg_class_frequency_total,
    avg_class_frequency_current_month,
    ROUND(
        avg_class_frequency_current_month / NULLIF(avg_class_frequency_total, 0),
        3
    ) AS freq_decay_ratio,
    CASE
        WHEN avg_class_frequency_current_month * 4.0 < 1.0 THEN '1_Ghost_Dormant'
        WHEN lifetime <= 2 THEN '2_Onboarding'
        WHEN avg_class_frequency_total > 0
             AND (avg_class_frequency_current_month / avg_class_frequency_total) <= 0.70
             THEN '3_Slipping_At_Risk'
        WHEN month_to_end_contract <= 1 THEN '4_Renewal_Window'
        ELSE '5_Loyal_Active'
    END AS lifecycle_stage,
    churn
FROM raw_gym_members;
