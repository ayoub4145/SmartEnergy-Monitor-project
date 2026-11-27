/*
Ce modèle va :
- convertir les dates et heures ;
- convertir les mesures en nombres ;
- remplacer les valeurs ? par NULL ;
- éliminer les lignes dont la date ou l'heure est invalide.
*/

WITH source AS (

    SELECT *
    FROM {{ source('bronze', 'RAW_ENERGY_CONSUMPTION_RAW') }}

),

cleaned AS (

    SELECT
        TRY_TO_DATE(DATE_RAW, 'DD/MM/YYYY') AS DATE_VALUE,
        TRY_TO_TIME(TIME_RAW) AS TIME_VALUE,

        TRY_TO_DOUBLE(NULLIF(GLOBAL_ACTIVE_POWER_RAW, '?'))
            AS GLOBAL_ACTIVE_POWER,

        TRY_TO_DOUBLE(NULLIF(GLOBAL_REACTIVE_POWER_RAW, '?'))
            AS GLOBAL_REACTIVE_POWER,

        TRY_TO_DOUBLE(NULLIF(VOLTAGE_RAW, '?'))
            AS VOLTAGE,

        TRY_TO_DOUBLE(NULLIF(GLOBAL_INTENSITY_RAW, '?'))
            AS GLOBAL_INTENSITY,

        TRY_TO_DOUBLE(NULLIF(SUB_METERING_1_RAW, '?'))
            AS SUB_METERING_1,

        TRY_TO_DOUBLE(NULLIF(SUB_METERING_2_RAW, '?'))
            AS SUB_METERING_2,

        TRY_TO_DOUBLE(NULLIF(SUB_METERING_3_RAW, '?'))
            AS SUB_METERING_3

    FROM source

)

SELECT *
FROM cleaned
WHERE DATE_VALUE IS NOT NULL
  AND TIME_VALUE IS NOT NULL