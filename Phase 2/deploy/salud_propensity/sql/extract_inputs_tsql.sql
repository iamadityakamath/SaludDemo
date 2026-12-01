/* =====================================================================================================================
   Salud payment propensity: model inputs from the CRM tables (SQL Server / T-SQL).

   Same logic as extract_inputs_postgres.sql, which reproduces the training data exactly on the 84 package calls.
   This file is a translation for Salud's CRM: option fields are their numeric codes (Oct 14 schema handoff), and
   Exclude Transaction = Include is applied. Check it once with README, step 3 ("Check the SQL on known calls").

   Two modes (set @Mode):
     'calls'    one row per recorded call between @From and @To (as of each call's date and time):
                the post_call sheet, training rows (with outcomes) and back-tests.
     'worklist' one row per patient with accounts placed by @AsOf (as of @AsOf), channel = @Channel:
                the pre_call sheet for ranking who to call.

   Output columns: patient_id, call_id, as_of, n_payments_90d, days_since_last_payment (NULL = never paid),
   n_payments_365d, paid_share_so_far, last_payment_amount, days_since_first_placement, days_since_last_placement,
   channel, action_payment_plan, promised_to_pay, spoke_with_agent, the 14 extra history inputs some team models use
   (n_accounts … amount_adjustments_365d), payment_taken_on_call, has_account_data, outcome_known, paid_30d,
   paid_after_call_30d.
   Sheets (README, step 2): pre_call = has_account_data = 1; post_call = also payment_taken_on_call = 0;
   training = also outcome_known = 1, with the outcome column.
   ===================================================================================================================== */

DECLARE @Mode     varchar(10)   = 'calls';                      -- 'calls' or 'worklist'
DECLARE @From     datetime2     = '2026-01-01';                 -- calls mode: first call date/time included
DECLARE @To       datetime2     = '2026-12-31 23:59:59';        -- calls mode: last call date/time included
DECLARE @AsOf     datetime2     = SYSDATETIME();                -- worklist mode: the moment of scoring (local time)
DECLARE @Channel  nvarchar(60)  = N'Outbound Call, Campaign';   -- worklist mode: the planned channel

/* Option codes (schema handoff). Change here only if Salud's CRM uses other values. */
DECLARE @TXN_PAYMENT      int = 785570000;   -- salud_gphpvreceipts.salud_TXNType            = Payment
DECLARE @PAY_PATIENT      int = 785570000;   -- salud_gphpvreceipts.salud_PaymentType        = Patient Payment
DECLARE @TXN_INCLUDE      int = 785570001;   -- salud_gphpvreceipts.salud_ExcludeTransaction = Include
DECLARE @DISP_CSR         int = 100000005;   -- salud_CallDisposition    = Spoke with CSR
DECLARE @RES_PROMISED     int = 785570003;   -- salud_CollectionResult   = Promised to Pay
DECLARE @ACT_SETUP_PLAN   varchar(12) = '785570006';  -- salud_ActionsTaken (multi-select) = Set Up Payment Plan
DECLARE @ACT_UPDATE_PLAN  varchar(12) = '785570015';  --                                   = Update Payment Plan
DECLARE @PAY_INSURANCE    int = 785570001;   -- salud_gphpvreceipts.salud_PaymentType        = Insurance Payment
DECLARE @TXN_ADJUSTMENT   int = 785570001;   -- salud_gphpvreceipts.salud_TXNType            = Adjustment
DECLARE @HB_HOSPITAL      int = 785570000;   -- salud_gphpvaccounts.salud_HBPB               = Hospital Account
DECLARE @HB_PHYSICIAN     int = 785570001;   --                                              = Physician Account

;WITH
points AS (                                                    -- who is scored, and as of when
    SELECT ch.salud_gphpvcontacthistoryId AS point_id, ch.salud_gphpvcontacthistoryId AS call_id, ch.salud_GuarantorId AS patient_id,
           ch.salud_DateandTimeofContact AS as_of, CAST(ch.salud_DateandTimeofContact AS date) AS d0,
           CASE ch.salud_ConnectionType WHEN 785570000 THEN N'Inbound Call' WHEN 785570001 THEN N'Inbound Call, Returned Call'
                WHEN 785570002 THEN N'Outbound Call, Manual' WHEN 785570003 THEN N'Outbound Call, Campaign'
                WHEN 785570004 THEN N'Outbound Call, No Connection' ELSE N'Other' END AS channel,
           ch.salud_CallDisposition AS disposition, ch.salud_CollectionResult AS result,
           CONCAT(',', REPLACE(COALESCE(CAST(ch.salud_ActionsTaken AS varchar(1700)), ''), ' ', ''), ',') AS actions,
           COALESCE(ch.salud_PaymentAmount, 0) AS payment_amount
    FROM salud_gphpvcontacthistory ch
    WHERE @Mode = 'calls' AND ch.salud_DateandTimeofContact BETWEEN @From AND @To
      AND ch.salud_ConnectionType IN (785570000, 785570001, 785570002, 785570003, 785570004)   -- phone calls only
    UNION ALL
    SELECT g.salud_GuarantorId, NULL, g.salud_GuarantorId, @AsOf, CAST(@AsOf AS date), @Channel, NULL, NULL, ',,', 0
    FROM (SELECT DISTINCT salud_GuarantorId FROM salud_gphpvaccounts
          WHERE salud_GuarantorId IS NOT NULL AND CAST(salud_PlacementDate AS date) <= CAST(@AsOf AS date)) g
    WHERE @Mode = 'worklist'
),
pay AS (                                                       -- patient payments (the label's own definition)
    SELECT r.salud_Guarantor AS patient_id, CAST(r.salud_PostDate AS date) AS pay_day, r.salud_Amount AS amount
    FROM salud_gphpvreceipts r
    WHERE r.salud_TXNType = @TXN_PAYMENT AND r.salud_PaymentType = @PAY_PATIENT AND r.salud_ExcludeTransaction = @TXN_INCLUDE
),
placed AS (                                                    -- accounts placed on or before the as-of day
    SELECT p.point_id, MIN(a.salud_PlacementDate) AS first_placed, MAX(a.salud_PlacementDate) AS last_placed,
           SUM(a.salud_PlacementPatientBalance) AS balance_placed, COUNT(*) AS n_accounts,
           SUM(CASE WHEN a.salud_HBPB = @HB_HOSPITAL THEN 1 ELSE 0 END)  AS n_hospital_accounts,
           SUM(CASE WHEN a.salud_HBPB = @HB_PHYSICIAN THEN 1 ELSE 0 END) AS n_physician_accounts,
           MAX(CASE WHEN a.salud_DischargeDate <= p.as_of THEN a.salud_DischargeDate END) AS last_discharge
    FROM points p JOIN salud_gphpvaccounts a
      ON a.salud_GuarantorId = p.patient_id AND CAST(a.salud_PlacementDate AS date) <= p.d0
    GROUP BY p.point_id
),
hist AS (                                                      -- patient payments on days BEFORE the as-of day
    SELECT p.point_id, p.patient_id, p.d0,
           SUM(CASE WHEN y.pay_day >= DATEADD(day, -90, p.d0) THEN 1 ELSE 0 END)  AS n_payments_90d,
           SUM(CASE WHEN y.pay_day >= DATEADD(day, -365, p.d0) THEN 1 ELSE 0 END) AS n_payments_365d,
           COUNT(*) AS n_payments_ever,
           SUM(CASE WHEN y.pay_day >= DATEADD(day, -90, p.d0) THEN y.amount ELSE 0 END)  AS amount_paid_90d,
           SUM(CASE WHEN y.pay_day >= DATEADD(day, -365, p.d0) THEN y.amount ELSE 0 END) AS amount_paid_365d,
           SUM(y.amount) AS amount_paid_ever,
           MAX(y.pay_day) AS last_pay_day
    FROM points p JOIN pay y ON y.patient_id = p.patient_id AND y.pay_day < p.d0
    GROUP BY p.point_id, p.patient_id, p.d0
),
hist2 AS (
    SELECT h.point_id,
           (SELECT SUM(y.amount) FROM pay y WHERE y.patient_id = h.patient_id AND y.pay_day = h.last_pay_day) AS last_payment_amount,
           (SELECT SUM(y.amount) FROM pay y JOIN placed pl ON pl.point_id = h.point_id
             WHERE y.patient_id = h.patient_id AND y.pay_day < h.d0
               AND y.pay_day >= CAST(pl.first_placed AS date)) AS paid_since_placement
    FROM hist h
),
ins AS (                                                       -- insurance payments and adjustments, 365 days before
    SELECT p.point_id,
           SUM(CASE WHEN r.salud_TXNType = @TXN_PAYMENT AND r.salud_PaymentType = @PAY_INSURANCE THEN 1 ELSE 0 END)        AS n_insurance_payments_365d,
           SUM(CASE WHEN r.salud_TXNType = @TXN_PAYMENT AND r.salud_PaymentType = @PAY_INSURANCE THEN r.salud_Amount ELSE 0 END) AS amount_insurance_365d,
           SUM(CASE WHEN r.salud_TXNType = @TXN_ADJUSTMENT THEN 1 ELSE 0 END)                                              AS n_adjustments_365d,
           SUM(CASE WHEN r.salud_TXNType = @TXN_ADJUSTMENT THEN ABS(r.salud_Amount) ELSE 0 END)                            AS amount_adjustments_365d
    FROM points p JOIN salud_gphpvreceipts r
      ON r.salud_Guarantor = p.patient_id AND CAST(r.salud_PostDate AS date) < p.d0
     AND CAST(r.salud_PostDate AS date) >= DATEADD(day, -365, p.d0)
    GROUP BY p.point_id
),
outcome AS (                                                   -- training only: payments in the 30-day window
    SELECT p.point_id,
           MAX(CASE WHEN y.pay_day BETWEEN p.d0 AND DATEADD(day, 30, p.d0) THEN 1 ELSE 0 END) AS paid_30d,
           MAX(CASE WHEN y.pay_day BETWEEN DATEADD(day, 1, p.d0) AND DATEADD(day, 30, p.d0) THEN 1 ELSE 0 END) AS paid_after_call_30d
    FROM points p JOIN pay y ON y.patient_id = p.patient_id
    GROUP BY p.point_id
),
data_end AS (SELECT CAST(MAX(salud_PostDate) AS date) AS last_day FROM salud_gphpvreceipts)
SELECT
    p.patient_id, p.call_id, p.as_of,
    COALESCE(h.n_payments_90d, 0)                                   AS n_payments_90d,
    DATEDIFF(day, h.last_pay_day, p.d0)                             AS days_since_last_payment,   -- NULL = never paid
    COALESCE(h.n_payments_365d, 0)                                  AS n_payments_365d,
    CASE WHEN COALESCE(pl.balance_placed, 0) > 0 THEN ROUND(CASE WHEN COALESCE(h2.paid_since_placement, 0) / pl.balance_placed > 1
              THEN 1.0 ELSE COALESCE(h2.paid_since_placement, 0) / pl.balance_placed END, 4) END AS paid_share_so_far,
    ROUND(COALESCE(h2.last_payment_amount, 0), 2)                   AS last_payment_amount,
    CAST(FLOOR(DATEDIFF_BIG(second, pl.first_placed, p.as_of) / 86400.0) AS int) AS days_since_first_placement,
    CAST(FLOOR(DATEDIFF_BIG(second, pl.last_placed,  p.as_of) / 86400.0) AS int) AS days_since_last_placement,
    p.channel,
    CASE WHEN p.actions LIKE CONCAT('%,', @ACT_SETUP_PLAN, ',%') OR p.actions LIKE CONCAT('%,', @ACT_UPDATE_PLAN, ',%') THEN 1 ELSE 0 END AS action_payment_plan,
    CASE WHEN p.result = @RES_PROMISED THEN 1 ELSE 0 END             AS promised_to_pay,
    CASE WHEN p.disposition = @DISP_CSR THEN 1 ELSE 0 END            AS spoke_with_agent,
    -- the 14 extra history inputs (used by some team models)
    COALESCE(pl.n_accounts, 0)                                      AS n_accounts,
    COALESCE(pl.n_hospital_accounts, 0)                             AS n_hospital_accounts,
    COALESCE(pl.n_physician_accounts, 0)                            AS n_physician_accounts,
    ROUND(COALESCE(pl.balance_placed, 0), 2)                        AS placement_balance,
    ROUND(CASE WHEN COALESCE(pl.balance_placed, 0) - COALESCE(h2.paid_since_placement, 0) > 0
               THEN COALESCE(pl.balance_placed, 0) - COALESCE(h2.paid_since_placement, 0) ELSE 0 END, 2) AS balance_at_t,
    CAST(FLOOR(DATEDIFF_BIG(second, pl.last_discharge, p.as_of) / 86400.0) AS int) AS days_since_last_discharge,  -- NULL = none yet
    ROUND(COALESCE(h.amount_paid_90d, 0), 2)                        AS amount_paid_90d,
    ROUND(COALESCE(h.amount_paid_365d, 0), 2)                       AS amount_paid_365d,
    COALESCE(h.n_payments_ever, 0)                                  AS n_payments_ever,
    ROUND(COALESCE(h.amount_paid_ever, 0), 2)                       AS amount_paid_ever,
    COALESCE(i.n_insurance_payments_365d, 0)                        AS n_insurance_payments_365d,
    ROUND(COALESCE(i.amount_insurance_365d, 0), 2)                  AS amount_insurance_365d,
    COALESCE(i.n_adjustments_365d, 0)                               AS n_adjustments_365d,
    ROUND(COALESCE(i.amount_adjustments_365d, 0), 2)                AS amount_adjustments_365d,
    CASE WHEN p.payment_amount > 0 OR p.result IN (785570000, 785570001, 785570011, 785570012) THEN 1 ELSE 0 END AS payment_taken_on_call,
         -- results that start with "Paid": Paid Guarantor Balance in Full, Paid at Least One Account in Full,
         -- Paid Full / Partial Monthly Payment Plan Amount
    CASE WHEN EXISTS (SELECT 1 FROM salud_gphpvaccounts a WHERE a.salud_GuarantorId = p.patient_id) THEN 1 ELSE 0 END AS has_account_data,
    CASE WHEN DATEADD(day, 30, p.d0) <= (SELECT last_day FROM data_end) THEN 1 ELSE 0 END AS outcome_known,
    COALESCE(o.paid_30d, 0)                                         AS paid_30d,
    COALESCE(o.paid_after_call_30d, 0)                              AS paid_after_call_30d
FROM points p
LEFT JOIN placed pl ON pl.point_id = p.point_id
LEFT JOIN hist h    ON h.point_id = p.point_id
LEFT JOIN hist2 h2  ON h2.point_id = p.point_id
LEFT JOIN ins i     ON i.point_id = p.point_id
LEFT JOIN outcome o ON o.point_id = p.point_id
ORDER BY p.as_of, p.patient_id;
