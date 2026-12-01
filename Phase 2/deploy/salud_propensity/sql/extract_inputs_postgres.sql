-- Model inputs for every recorded call, one row per call: the pre_call sheet's columns, the post_call flags and the
-- outcome columns, computed exactly as the training data was. PostgreSQL version, written for the project's copy of
-- Salud's final package (schema "final": option fields stored as their labels). It is the tested reference: on the 84
-- package calls it reproduces the training file's inputs exactly (README, "How the SQL was checked").
-- For Salud's live CRM use extract_inputs_tsql.sql (same logic, SQL Server).
--
-- Columns: patient_id, call_id, as_of, the 7 history inputs, channel, the 3 call flags, payment_taken_on_call,
-- has_account_data, outcome_known, paid_30d, paid_after_call_30d.
-- pre_call sheet  = rows with has_account_data = 1 (all columns up to channel).
-- post_call sheet = rows with has_account_data = 1 and payment_taken_on_call = 0 (history columns + the 3 call flags).
-- Training adds the outcome columns, on rows with outcome_known = 1.

WITH calls AS (
    SELECT ch."salud_gphpvcontacthistoryId" AS call_id,
           ch."salud_GuarantorId"          AS patient_id,
           ch."salud_DateandTimeofContact"  AS as_of,
           ch."salud_DateandTimeofContact"::date AS d0,
           ch."salud_ConnectionType"        AS channel,
           ch."salud_CallDisposition"       AS disposition,
           ch."salud_CollectionResult"      AS result,
           ch."salud_ActionsTaken"          AS actions,
           COALESCE(ch."salud_PaymentAmount", 0) AS payment_amount
    FROM final.contact_history ch
),
pay AS (           -- patient payments: Payment + Patient Payment (+ Exclude Transaction = Include where the column exists)
    SELECT t."salud_Guarantor" AS patient_id, t."salud_PostDate"::date AS pay_day, t."salud_Amount" AS amount
    FROM final.transactions t
    WHERE t."salud_TXNType" = 'Payment' AND t."salud_PaymentType" = 'Patient Payment'
),
acc AS (
    SELECT a."salud_GuarantorId" AS patient_id, a."salud_PlacementDate" AS placed, a."salud_PlacementPatientBalance" AS balance
    FROM final.accounts a
),
placed AS (        -- accounts placed on or before the call day
    SELECT c.call_id, MIN(a.placed) AS first_placed, MAX(a.placed) AS last_placed, SUM(a.balance) AS balance_placed
    FROM calls c JOIN acc a ON a.patient_id = c.patient_id AND a.placed::date <= c.d0
    GROUP BY c.call_id
),
hist AS (          -- patient payments on days before the call day
    SELECT c.call_id,
           COUNT(*) FILTER (WHERE p.pay_day >= c.d0 - 90)  AS n_payments_90d,
           COUNT(*) FILTER (WHERE p.pay_day >= c.d0 - 365) AS n_payments_365d,
           MAX(p.pay_day) AS last_pay_day
    FROM calls c JOIN pay p ON p.patient_id = c.patient_id AND p.pay_day < c.d0
    GROUP BY c.call_id
),
hist2 AS (
    SELECT h.call_id,
           (SELECT SUM(p.amount) FROM pay p JOIN calls c ON c.call_id = h.call_id
             WHERE p.patient_id = c.patient_id AND p.pay_day = h.last_pay_day) AS last_payment_amount,
           (SELECT SUM(p.amount) FROM pay p JOIN calls c ON c.call_id = h.call_id JOIN placed pl ON pl.call_id = h.call_id
             WHERE p.patient_id = c.patient_id AND p.pay_day < c.d0 AND p.pay_day >= pl.first_placed::date) AS paid_since_placement
    FROM hist h
),
outcome AS (
    SELECT c.call_id,
           MAX(CASE WHEN p.pay_day BETWEEN c.d0 AND c.d0 + 30 THEN 1 ELSE 0 END)     AS paid_30d,
           MAX(CASE WHEN p.pay_day BETWEEN c.d0 + 1 AND c.d0 + 30 THEN 1 ELSE 0 END) AS paid_after_call_30d
    FROM calls c JOIN pay p ON p.patient_id = c.patient_id
    GROUP BY c.call_id
),
data_end AS (SELECT MAX("salud_PostDate")::date AS last_day FROM final.transactions)
SELECT
    c.patient_id, c.call_id, c.as_of,
    COALESCE(h.n_payments_90d, 0)  AS n_payments_90d,
    c.d0 - h.last_pay_day          AS days_since_last_payment,          -- NULL = never paid
    COALESCE(h.n_payments_365d, 0) AS n_payments_365d,
    CASE WHEN COALESCE(pl.balance_placed, 0) > 0
         THEN ROUND(LEAST(COALESCE(h2.paid_since_placement, 0) / pl.balance_placed, 1), 4) END AS paid_share_so_far,
    ROUND(COALESCE(h2.last_payment_amount, 0), 2) AS last_payment_amount,
    FLOOR(EXTRACT(EPOCH FROM c.as_of - pl.first_placed) / 86400)::int AS days_since_first_placement,
    FLOOR(EXTRACT(EPOCH FROM c.as_of - pl.last_placed) / 86400)::int  AS days_since_last_placement,
    c.channel,
    CASE WHEN c.actions LIKE '%Set Up Payment Plan%' OR c.actions LIKE '%Update Payment Plan%' THEN 1 ELSE 0 END AS action_payment_plan,
    CASE WHEN c.result = 'Promised to Pay' THEN 1 ELSE 0 END AS promised_to_pay,
    CASE WHEN c.disposition = 'Spoke with CSR' THEN 1 ELSE 0 END AS spoke_with_agent,
    CASE WHEN c.payment_amount > 0 OR c.result LIKE 'Paid%' THEN 1 ELSE 0 END AS payment_taken_on_call,
    CASE WHEN EXISTS (SELECT 1 FROM acc a WHERE a.patient_id = c.patient_id) THEN 1 ELSE 0 END AS has_account_data,
    CASE WHEN c.d0 + 30 <= (SELECT last_day FROM data_end) THEN 1 ELSE 0 END AS outcome_known,
    COALESCE(o.paid_30d, 0) AS paid_30d,
    COALESCE(o.paid_after_call_30d, 0) AS paid_after_call_30d
FROM calls c
LEFT JOIN placed pl ON pl.call_id = c.call_id
LEFT JOIN hist h    ON h.call_id = c.call_id
LEFT JOIN hist2 h2  ON h2.call_id = c.call_id
LEFT JOIN outcome o ON o.call_id = c.call_id
ORDER BY c.as_of, c.call_id;
