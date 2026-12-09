const form = document.getElementById("weatherForm");
const liveForm = document.getElementById("liveWeatherForm");
const visibility = document.getElementById("visibility");
const message = document.getElementById("resultMessage");
const error = document.getElementById("errorMessage");
const liveVisibilityRow = document.getElementById("liveVisibilityRow");
const liveVisibility = document.getElementById("liveVisibility");
const livePrecipitationRow = document.getElementById("livePrecipitationRow");
const livePrecipitation = document.getElementById("livePrecipitation");
const resultCard = document.getElementById("predictionCard");
const liveDashboard = document.getElementById("liveDashboard");
const appHeader = document.getElementById("appHeader");
const predictionPage = document.getElementById("predictionPage");
const openDashboardBtn = document.getElementById("openDashboardBtn");
const backToPredictionBtn = document.getElementById("backToPredictionBtn");
const forecastStatus = document.getElementById("forecastStatus");
const forecastTimeBasis = document.querySelector(
    ".forecast-section .forecast-units"
);
const forecastCaption = document.querySelector(
    ".forecast-section .forecast-chart-card .chart-caption"
);
const forecastDaysContainer = document.getElementById("forecastDays");
const temperatureChart = document.getElementById("temperatureChart");
const precipitationChart = document.getElementById("precipitationChart");
const windChart = document.getElementById("windChart");
const historyDate = document.getElementById("historyDate");
const historyStatus = document.getElementById("historyStatus");
const historyHoursTable = document.getElementById("historyHours");
const historyDayDetails = document.getElementById("historyDayDetails");
const historyChartContainers = [
    document.getElementById("historyTemperatureChart"),
    document.getElementById("historyHumidityChart"),
    document.getElementById("historyPrecipitationChart"),
    document.getElementById("historyWindChart"),
    document.getElementById("historyCloudChart"),
    document.getElementById("historyPressureChart"),
    document.getElementById("historySolarChart")
];
const historyHeatmapPanel = document.getElementById("historyHeatmapPanel");
const historyHeatmap = document.getElementById("historyHeatmap");
const historyHourDetails = document.getElementById("historyHourDetails");
const cityInput = document.getElementById("city");
const citySuggestions = document.getElementById("citySuggestions");
const liveWeatherStatus = document.getElementById("liveWeatherStatus");
let suggestionTimer;
let suggestionRequest = 0;
let selectedLocation = null;
let lastLiveRequest = null;
let lastLiveFetchAt = 0;
let liveTimezone = null;
let liveClockBase = null;
let liveClockStartedAt = 0;
let currentWeatherForHistory = null;
let selectedHistoryHour = null;
let loadedHistoryHours = [];
let loadedHistoryLocation = null;

const LIVE_REFRESH_INTERVAL = 10 * 60 * 1000;
const SVG_NS = "http://www.w3.org/2000/svg";

function updateDashboardClock() {
    const clockElement = document.getElementById("dashboardLocalTime");
    if (!clockElement) {
        return;
    }

    if (liveTimezone) {
        try {
            clockElement.textContent =
                new Intl.DateTimeFormat("en-GB", {
                    timeZone: liveTimezone,
                    hour: "2-digit",
                    minute: "2-digit",
                    second: "2-digit",
                    hourCycle: "h23"
                }).format(new Date());
            return;
        } catch (err) {
            liveTimezone = null;
        }
    }

    if (!liveClockBase) {
        clockElement.textContent = "--:--:--";
        return;
    }

    const elapsedSeconds = Math.max(
        0,
        Math.floor((Date.now() - liveClockStartedAt) / 1000)
    );
    const clock = new Date(liveClockBase + elapsedSeconds * 1000);
    clockElement.textContent =
        `${String(clock.getUTCHours()).padStart(2, "0")}:` +
        `${String(clock.getUTCMinutes()).padStart(2, "0")}:` +
        `${String(clock.getUTCSeconds()).padStart(2, "0")}`;
}

function updateWeatherScene(result) {
    const code = Number(result.weather_code);
    let weather = "cloudy";

    if ([45, 48].includes(code)) {
        weather = "fog";
    } else if ([95, 96, 99].includes(code)) {
        weather = "storm";
    } else if ([71, 73, 75, 77, 85, 86].includes(code)) {
        weather = "snow";
    } else if (
        [51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82].includes(code)
    ) {
        weather = "rain";
    } else if (code === 0) {
        weather = "sunny";
    } else if ([1, 2].includes(code)) {
        weather = "partly-cloudy";
    }

    const localTimePart = String(result.local_time || "").split(/[T ]/, 2)[1] || "";
    const localHour = Number(localTimePart.slice(0, 2));
    const scene = document.getElementById("weatherScene");
    scene.dataset.weather = weather;
    scene.dataset.time =
        Number.isFinite(localHour) && (localHour < 6 || localHour >= 19)
            ? "night"
            : "day";
}

function showLiveDashboard(result) {
    liveTimezone = result.timezone;
    const localTimeMatch =
        /^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{1,2}):(\d{2})(?::(\d{2}))?)/.exec(
            String(result.local_time || "")
        );
    liveClockBase = localTimeMatch
        ? Date.UTC(
            Number(localTimeMatch[1]),
            Number(localTimeMatch[2]) - 1,
            Number(localTimeMatch[3]),
            Number(localTimeMatch[4] || 0),
            Number(localTimeMatch[5] || 0),
            Number(localTimeMatch[6] || 0)
        )
        : null;
    liveClockStartedAt = Date.now();
    updateWeatherScene(result);
    document.getElementById("dashboardTemperature").textContent =
        `${result.temperature} °C`;
    document.getElementById("dashboardCondition").textContent =
        result.weather_condition;
    document.getElementById("dashboardHumidity").textContent =
        `${result.humidity}%`;
    document.getElementById("dashboardWind").textContent =
        `${result.wind_speed} km/h`;
    document.getElementById("dashboardPrecipitation").textContent =
        `${result.precipitation_mm} mm`;
    document.getElementById("dashboardVisibility").textContent =
        `${result.api_visibility_km} km`;
    document.getElementById("dashboardCloudCover").textContent =
        `${result.cloud_cover_percent}%`;
    document.getElementById("dashboardPressure").textContent =
        `${result.pressure_hpa} hPa`;
    document.getElementById("dashboardUpdated").textContent =
        `Weather data: ${result.local_time.replace("T", " ")}`;
    if (liveClockBase) {
        const fallbackClock = new Date(liveClockBase);
        document.getElementById("dashboardLocalTime").textContent =
            `${String(fallbackClock.getUTCHours()).padStart(2, "0")}:` +
            `${String(fallbackClock.getUTCMinutes()).padStart(2, "0")}:` +
            `${String(fallbackClock.getUTCSeconds()).padStart(2, "0")}`;
    }
    updateDashboardClock();
}

async function getApiResponse(url, options) {
    const response = await fetch(url, options);
    const result = await response.json();

    if (!response.ok) {
        const detail = result.detail;
        throw new Error(
            typeof detail === "string"
                ? detail
                : detail
                    ? JSON.stringify(detail)
                    : "The request could not be completed."
        );
    }

    return result;
}

function showPrediction(result, description, liveConditions) {
    resultCard.hidden = false;
    visibility.innerHTML =
        `${result.predicted_visibility_km} <span>km</span>`;
    message.textContent = description;
    liveVisibilityRow.hidden = liveConditions === undefined;
    livePrecipitationRow.hidden = liveConditions === undefined;

    if (liveConditions !== undefined) {
        liveVisibility.textContent = `${liveConditions.visibility} km`;
        const precipitationType =
            liveConditions.precipitationType === "Unknown"
                ? "None"
                : liveConditions.precipitationType;
        livePrecipitation.textContent =
            `${precipitationType} · ${liveConditions.precipitationMm} mm`;
    }
}

function formatForecastDate(dateValue) {
    return new Intl.DateTimeFormat(undefined, {
        weekday: "short",
        month: "short",
        day: "numeric",
        timeZone: "UTC"
    }).format(new Date(`${dateValue}T12:00:00Z`));
}

function formatSunTime(value) {
    if (!value) {
        return "Unavailable";
    }

    const timeMatch = /(?:T| )(\d{1,2}):(\d{2})/.exec(String(value));
    if (!timeMatch) {
        return value;
    }

    const hour = Number(timeMatch[1]);
    const minute = timeMatch[2];
    const suffix = hour >= 12 ? "PM" : "AM";
    const hour12 = hour % 12 || 12;
    return `${hour12}:${minute} ${suffix}`;
}

function showSelectedForecastDay(day) {
    const details = document.getElementById("selectedForecastDetails");
    document.getElementById("selectedForecastDate").textContent =
        formatForecastDate(day.date);
    document.getElementById("selectedForecastCondition").textContent =
        day.condition;
    document.getElementById("selectedForecastDayHigh").textContent =
        `${day.day_high_c} °C`;
    document.getElementById("selectedForecastNightLow").textContent =
        `${day.night_low_c} °C`;
    document.getElementById("selectedForecastRain").textContent =
        `${day.precipitation_mm} mm`;
    document.getElementById("selectedForecastRainChance").textContent =
        Number.isFinite(day.precipitation_probability_percent)
            ? `${day.precipitation_probability_percent}%`
            : "Unavailable";
    document.getElementById("selectedForecastWind").textContent =
        `${day.wind_speed_max_kmh} km/h`;
    document.getElementById("selectedForecastSunrise").textContent =
        formatSunTime(day.sunrise);
    document.getElementById("selectedForecastSunset").textContent =
        formatSunTime(day.sunset);
    details.hidden = false;
}

function renderWeatherChart(container, days, series) {
    container.replaceChildren();
    const values = days.flatMap(day =>
        series.map(item => Number(day[item.key]))
    );
    const minimum = Math.min(0, ...values);
    const maximum = Math.max(0, ...values);
    const range = maximum - minimum || 1;

    for (const day of days) {
        const column = document.createElement("div");
        column.className = "chart-column";
        const stack = document.createElement("div");
        stack.className = "chart-bar-stack";

        for (const item of series) {
            const value = Number(day[item.key]);
            const bar = document.createElement("span");
            bar.className = `chart-bar ${item.className}`;
            bar.style.height =
                `${Math.max(3, ((value - minimum) / range) * 100)}%`;
            bar.title = `${item.label}: ${value} ${item.unit}`;
            stack.appendChild(bar);
        }

        const label = document.createElement("span");
        label.className = "chart-day-label";
        label.textContent =
            formatForecastDate(day.date).split(" ")[0].replace(",", "");
        column.append(stack, label);
        container.appendChild(column);
    }

    container.setAttribute(
        "aria-label",
        series.map(item => item.label).join(" and ")
            + ` for the next ${days.length} days`
    );
}

function renderSevenDayForecast(forecast) {
    const days = forecast.days;
    forecastDaysContainer.replaceChildren();
    document.getElementById("selectedForecastDetails").hidden = !days.length;

    for (const day of days) {
        const card = document.createElement("article");
        card.className = "forecast-day";

        const heading = document.createElement("h4");
        heading.textContent = formatForecastDate(day.date);

        const condition = document.createElement("p");
        condition.className = "forecast-condition";
        condition.textContent = day.condition;

        const temperatures = document.createElement("p");
        temperatures.className = "forecast-temperature";
        temperatures.append("Day ");
        const dayHigh = document.createElement("strong");
        dayHigh.textContent = `${day.day_high_c}°`;
        temperatures.append(dayHigh, document.createElement("br"), "Night ");
        const nightLow = document.createElement("strong");
        nightLow.textContent = `${day.night_low_c}°`;
        temperatures.append(nightLow);

        const rain = document.createElement("p");
        rain.className = "forecast-day-detail";
        const rainChance = Number.isFinite(
            day.precipitation_probability_percent
        )
            ? ` · ${day.precipitation_probability_percent}% chance`
            : " · chance unavailable";
        rain.textContent = `Rain ${day.precipitation_mm} mm${rainChance}`;

        const wind = document.createElement("p");
        wind.className = "forecast-day-detail";
        wind.textContent = `Wind up to ${day.wind_speed_max_kmh} km/h`;

        const sun = document.createElement("p");
        sun.className = "forecast-day-detail";
        sun.textContent = day.sunrise && day.sunset
            ? `Sunrise ${formatSunTime(day.sunrise)} · Sunset ${formatSunTime(day.sunset)}`
            : "Sunrise/sunset unavailable";

        const viewButton = document.createElement("button");
        viewButton.type = "button";
        viewButton.className = "forecast-day-button";
        viewButton.textContent = "View day";

        const selectDay = function() {
            forecastDaysContainer.querySelectorAll(".forecast-day").forEach(function(item) {
                item.classList.remove("is-selected");
                const dayButton = item.querySelector(".forecast-day-button");
                if (dayButton) {
                    dayButton.setAttribute("aria-pressed", "false");
                    dayButton.textContent = "View day";
                }
            });
            card.classList.add("is-selected");
            viewButton.setAttribute("aria-pressed", "true");
            viewButton.textContent = "Selected day";
            showSelectedForecastDay(day);
        };

        viewButton.setAttribute("aria-pressed", "false");
        viewButton.addEventListener("click", function(event) {
            event.preventDefault();
            event.stopPropagation();
            selectDay();
            document.getElementById("selectedForecastDetails").scrollIntoView({
                behavior: "smooth",
                block: "nearest"
            });
        });

        card.append(heading, condition, temperatures, rain, wind, sun, viewButton);
        forecastDaysContainer.appendChild(card);
    }

    if (days.length) {
        const firstCard = forecastDaysContainer.querySelector(".forecast-day");
        if (firstCard) {
            firstCard.classList.add("is-selected");
            const firstButton = firstCard.querySelector(".forecast-day-button");
            if (firstButton) {
                firstButton.setAttribute("aria-pressed", "true");
                firstButton.textContent = "Selected day";
            }
        }
        showSelectedForecastDay(days[0]);
    }

    renderWeatherChart(temperatureChart, days, [
        {
            key: "day_high_c",
            label: "Day high",
            unit: "°C",
            className: "chart-bar-day"
        },
        {
            key: "night_low_c",
            label: "Night low",
            unit: "°C",
            className: "chart-bar-night"
        }
    ]);
    renderWeatherChart(precipitationChart, days, [
        {
            key: "precipitation_mm",
            label: "Rain",
            unit: "mm",
            className: "chart-bar-rain"
        }
    ]);
    renderWeatherChart(windChart, days, [
        {
            key: "wind_speed_max_kmh",
            label: "Max wind",
            unit: "km/h",
            className: "chart-bar-wind"
        }
    ]);
    const usesUtc = forecast.timezone === "UTC";
    forecastTimeBasis.textContent = usesUtc
        ? "Dates and times in UTC"
        : "Local dates and times";
    const timeLabel = usesUtc
        ? "UTC"
        : `${forecast.timezone} local time`;
    const sourceLabel = forecast.source ? ` · ${forecast.source}` : "";
    forecastStatus.textContent =
        `Next ${days.length} days · ${timeLabel}${sourceLabel}`;
    forecastCaption.textContent = forecast.source === "MET Norway"
        ? "Rain probability is unavailable from the backup provider."
        : "Rain chance is shown on each day.";
}

async function loadSevenDayForecast(currentWeather) {
    forecastStatus.textContent = "Loading the next 7 days...";
    forecastDaysContainer.replaceChildren();
    document.getElementById("selectedForecastDetails").hidden = true;
    temperatureChart.replaceChildren();
    precipitationChart.replaceChildren();
    windChart.replaceChildren();

    const params = new URLSearchParams({
        latitude: currentWeather.latitude,
        longitude: currentWeather.longitude
    });

    try {
        const forecast = await getApiResponse(`/forecast?${params}`);
        renderSevenDayForecast(forecast);
    } catch (err) {
        console.error("Seven-day forecast failed:", err);
        forecastStatus.textContent =
            "Forecast temporarily unavailable. Please try again later.";
    }
}

function dateToInputValue(value) {
    const year = value.getFullYear();
    const month = String(value.getMonth() + 1).padStart(2, "0");
    const day = String(value.getDate()).padStart(2, "0");
    return `${year}-${month}-${day}`;
}

function initializeHistoryDates() {
    const latestAvailable = new Date();
    latestAvailable.setDate(latestAvailable.getDate() - 5);
    const latestValue = dateToInputValue(latestAvailable);

    historyDate.min = "1940-01-01";
    historyDate.max = latestValue;
    historyDate.value = latestValue;
}

function createSvgElement(tagName, attributes) {
    const element = document.createElementNS(SVG_NS, tagName);
    for (const [name, value] of Object.entries(attributes)) {
        element.setAttribute(name, value);
    }
    return element;
}

function formatHourlyTime(value) {
    return value.split("T")[1]?.slice(0, 5) || value;
}

function formatWeatherValue(value, digits = 1) {
    return value === null || value === undefined || !Number.isFinite(Number(value))
        ? "—"
        : Number(value).toFixed(digits);
}

function renderHistoryLineChart(container, hours, series) {
    container.replaceChildren();
    const values = hours.flatMap(hour =>
        series.map(item => hour[item.key])
    ).filter(value => value !== null && Number.isFinite(Number(value)))
        .map(Number);
    if (!values.length) {
        container.textContent = "No data available for this chart.";
        return;
    }
    let minimum = Math.min(...values);
    let maximum = Math.max(...values);
    if (minimum === maximum) {
        minimum -= 1;
        maximum += 1;
    }

    const width = Math.max(760, hours.length * 34);
    const height = 210;
    const left = 48;
    const right = 18;
    const top = 12;
    const bottom = 32;
    const plotWidth = width - left - right;
    const plotHeight = height - top - bottom;
    const xAt = index =>
        left + (hours.length > 1 ? index / (hours.length - 1) : 0) * plotWidth;
    const yAt = value =>
        top + ((maximum - value) / (maximum - minimum)) * plotHeight;
    const svg = createSvgElement("svg", {
        viewBox: `0 0 ${width} ${height}`,
        width,
        role: "img",
        "aria-label": `${series.map(item => item.label).join(" and ")} for the selected date`
    });

    for (let tick = 0; tick <= 4; tick += 1) {
        const value = maximum - (maximum - minimum) * tick / 4;
        const y = top + plotHeight * tick / 4;
        svg.appendChild(createSvgElement("line", {
            x1: left,
            y1: y,
            x2: width - right,
            y2: y,
            class: "history-grid-line"
        }));
        const label = createSvgElement("text", {
            x: left - 7,
            y: y + 3,
            "text-anchor": "end",
            class: "history-axis-label"
        });
        label.textContent = Number(value.toFixed(1)).toString();
        svg.appendChild(label);
    }

    const labelStep = Math.max(1, Math.ceil(hours.length / 8));
    const timeLabelIndices = [];
    for (let index = 0; index < hours.length; index += labelStep) {
        timeLabelIndices.push(index);
    }
    if (
        hours.length > 1 &&
        timeLabelIndices[timeLabelIndices.length - 1] !== hours.length - 1
    ) {
        timeLabelIndices.push(hours.length - 1);
    }
    for (const index of timeLabelIndices) {
        const label = createSvgElement("text", {
            x: xAt(index),
            y: height - 8,
            "text-anchor": "middle",
            class: "history-axis-label"
        });
        label.textContent = formatHourlyTime(hours[index].time);
        svg.appendChild(label);
    }

    for (const item of series) {
        let path = "";
        let segmentOpen = false;
        hours.forEach((hour, index) => {
            if (hour[item.key] === null || hour[item.key] === undefined) {
                segmentOpen = false;
                return;
            }
            const value = Number(hour[item.key]);
            if (!Number.isFinite(value)) {
                segmentOpen = false;
                return;
            }
            path += `${segmentOpen ? "L" : "M"}${xAt(index)},${yAt(value)} `;
            segmentOpen = true;
            const point = createSvgElement("circle", {
                cx: xAt(index),
                cy: yAt(value),
                r: 5,
                fill: item.color,
                class: `history-point${index === selectedHistoryHour ? " is-selected" : ""}`,
                "data-hour": index,
                tabindex: "0",
                role: "button",
                "aria-label": `${formatHourlyTime(hour.time)}, ${item.label}: ${value} ${item.unit}`
            });
            const title = createSvgElement("title", {});
            title.textContent =
                `${formatHourlyTime(hour.time)} · ${item.label}: ${value} ${item.unit}`;
            point.appendChild(title);
            point.addEventListener("click", () => selectHistoryHour(index));
            point.addEventListener("keydown", event => {
                if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    selectHistoryHour(index);
                }
            });
            svg.appendChild(point);
        });
        if (path) {
            svg.insertBefore(createSvgElement("path", {
                d: path,
                stroke: item.color,
                class: "history-series-line"
            }), svg.querySelector(".history-point"));
        }
    }

    container.appendChild(svg);
}

function selectHistoryHour(index) {
    const hour = loadedHistoryHours[index];
    if (!hour) {
        return;
    }
    selectedHistoryHour = index;
    historyHourDetails.hidden = false;
    document.getElementById("historyHourTitle").textContent =
        `Conditions at ${formatHourlyTime(hour.time)}`;
    document.getElementById("historyHourCondition").textContent = hour.condition;
    document.getElementById("historyHourTemperature").textContent =
        `${formatWeatherValue(hour.temperature_c)} °C / ${formatWeatherValue(hour.feels_like_c)} °C`;
    document.getElementById("historyHourHumidity").textContent =
        `${formatWeatherValue(hour.humidity_percent, 0)}%`;
    document.getElementById("historyHourRain").textContent =
        `${formatWeatherValue(hour.precipitation_mm)} mm`;
    document.getElementById("historyHourWind").textContent =
        `${formatWeatherValue(hour.wind_speed_kmh)} km/h · ${formatWeatherValue(hour.wind_direction_degrees, 0)}°`;
    document.getElementById("historyHourCloud").textContent =
        `${formatWeatherValue(hour.cloud_cover_percent, 0)}% · ${formatWeatherValue(hour.visibility_km)} km`;
    document.getElementById("historyHourPressure").textContent =
        `${formatWeatherValue(hour.pressure_hpa)} hPa`;
    document.getElementById("historyHourSolar").textContent =
        `${formatWeatherValue(hour.solar_radiation_wm2, 0)} W/m²`;
    historyHoursTable.querySelectorAll("tr").forEach(row => {
        row.classList.toggle("is-selected", Number(row.dataset.hour) === index);
    });
    historyChartContainers.forEach(container => {
        container.querySelectorAll(".history-point").forEach(point => {
            point.classList.toggle(
                "is-selected",
                Number(point.dataset.hour) === index
            );
        });
    });
    historyHeatmap.querySelectorAll("[data-hour]").forEach(cell => {
        cell.classList.toggle("is-selected", Number(cell.dataset.hour) === index);
    });
}

function renderHistoryHeatmap(hours) {
    const metrics = [
        { key: "temperature_c", label: "Temperature", unit: "°C" },
        { key: "feels_like_c", label: "Feels like", unit: "°C" },
        { key: "humidity_percent", label: "Humidity", unit: "%" },
        { key: "precipitation_mm", label: "Precipitation", unit: "mm" },
        { key: "wind_speed_kmh", label: "Wind speed", unit: "km/h" },
        { key: "cloud_cover_percent", label: "Cloud cover", unit: "%" },
        { key: "pressure_hpa", label: "Pressure", unit: "hPa" },
        { key: "solar_radiation_wm2", label: "Solar radiation", unit: "W/m²" }
    ];
    historyHeatmap.replaceChildren();
    historyHeatmap.style.gridTemplateColumns =
        `130px repeat(${hours.length}, minmax(24px, 1fr))`;
    historyHeatmap.style.minWidth = `${150 + hours.length * 32}px`;

    const metricHeader = document.createElement("span");
    metricHeader.className = "history-heatmap-label history-heatmap-heading";
    metricHeader.textContent = "Metric · hour";
    historyHeatmap.appendChild(metricHeader);
    for (const hour of hours) {
        const label = document.createElement("span");
        label.className = "history-heatmap-time";
        label.textContent = formatHourlyTime(hour.time).slice(0, 2);
        historyHeatmap.appendChild(label);
    }

    for (const metric of metrics) {
        const values = hours.map(hour => hour[metric.key])
            .filter(value => value !== null && Number.isFinite(Number(value)))
            .map(Number);
        const minimum = values.length ? Math.min(...values) : 0;
        const maximum = values.length ? Math.max(...values) : 0;
        const label = document.createElement("span");
        label.className = "history-heatmap-label";
        label.textContent = metric.label;
        historyHeatmap.appendChild(label);

        hours.forEach((hour, index) => {
            const value = hour[metric.key];
            const cell = document.createElement("span");
            cell.className = "history-heat-cell";
            cell.dataset.hour = index;
            cell.tabIndex = 0;
            cell.setAttribute("role", "button");
            cell.setAttribute(
                "aria-label",
                `${formatHourlyTime(hour.time)} ${metric.label}: ${formatWeatherValue(value)} ${metric.unit}`
            );
            cell.title = cell.getAttribute("aria-label");
            cell.textContent = formatWeatherValue(value, 0);
            if (value !== null && Number.isFinite(Number(value))) {
                const ratio = maximum === minimum
                    ? 0.5
                    : (Number(value) - minimum) / (maximum - minimum);
                cell.style.backgroundColor =
                    `hsl(${215 - ratio * 212} 72% ${87 - ratio * 32}%)`;
                cell.style.color = ratio > 0.62 ? "#fff" : "#29414b";
            } else {
                cell.classList.add("is-unavailable");
            }
            cell.addEventListener("click", () => selectHistoryHour(index));
            cell.addEventListener("keydown", event => {
                if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    selectHistoryHour(index);
                }
            });
            historyHeatmap.appendChild(cell);
        });
    }
}

function renderWeatherHistory(history) {
    const day = history.day;
    const hours = history.hours;
    loadedHistoryHours = hours;
    selectedHistoryHour = null;
    historyHoursTable.replaceChildren();
    historyChartContainers.forEach(container => container.replaceChildren());

    if (!hours.length) {
        historyStatus.textContent =
            "No hourly weather records were returned for that date.";
        return;
    }

    historyDayDetails.hidden = false;
    document.getElementById("historyDayTitle").textContent =
        formatForecastDate(day.date);
    document.getElementById("historyDayCondition").textContent = day.condition;
    document.getElementById("historyDayMean").textContent =
        day.temperature_mean_c === null
            ? "Unavailable"
            : `${day.temperature_mean_c} °C`;
    document.getElementById("historyDayRange").textContent =
        `${formatWeatherValue(day.temperature_max_c)} / ${formatWeatherValue(day.temperature_min_c)} °C`;
    document.getElementById("historyDayRain").textContent =
        day.precipitation_mm === null
            ? "Unavailable"
            : `${day.precipitation_mm} mm`;
    document.getElementById("historyDayWind").textContent =
        `${formatWeatherValue(day.wind_speed_max_kmh)} km/h`;
    document.getElementById("historyDaySun").textContent =
        `${day.sunrise ? day.sunrise.slice(-5) : "—"} / ${day.sunset ? day.sunset.slice(-5) : "—"}`;

    hours.forEach((hour, index) => {
        const row = document.createElement("tr");
        row.dataset.hour = index;
        row.tabIndex = 0;
        row.setAttribute(
            "aria-label",
            `Show conditions at ${formatHourlyTime(hour.time)}`
        );
        const values = [
            formatHourlyTime(hour.time),
            hour.condition,
            `${formatWeatherValue(hour.temperature_c)} °C`,
            `${formatWeatherValue(hour.humidity_percent, 0)}%`,
            `${formatWeatherValue(hour.precipitation_mm)} mm`,
            `${formatWeatherValue(hour.wind_speed_kmh)} km/h`,
            `${formatWeatherValue(hour.cloud_cover_percent, 0)}%`
        ];
        for (const value of values) {
            const cell = document.createElement("td");
            cell.textContent = value;
            row.appendChild(cell);
        }
        row.addEventListener("click", () => selectHistoryHour(index));
        row.addEventListener("keydown", event => {
            if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                selectHistoryHour(index);
            }
        });
        historyHoursTable.appendChild(row);
    });

    renderHistoryLineChart(historyChartContainers[0], hours, [
        {
            key: "temperature_c",
            label: "Temperature",
            unit: "°C",
            color: "#e6a73c"
        },
        {
            key: "feels_like_c",
            label: "Feels like",
            unit: "°C",
            color: "#718eae"
        }
    ]);
    renderHistoryLineChart(historyChartContainers[1], hours, [
        {
            key: "humidity_percent",
            label: "Humidity",
            unit: "%",
            color: "#718eae"
        }
    ]);
    renderHistoryLineChart(historyChartContainers[2], hours, [
        {
            key: "precipitation_mm",
            label: "Precipitation",
            unit: "mm",
            color: "#5da6ca"
        }
    ]);
    renderHistoryLineChart(historyChartContainers[3], hours, [
        {
            key: "wind_speed_kmh",
            label: "Wind speed",
            unit: "km/h",
            color: "#68a88c"
        }
    ]);
    renderHistoryLineChart(historyChartContainers[4], hours, [
        {
            key: "cloud_cover_percent",
            label: "Cloud cover",
            unit: "%",
            color: "#8093a7"
        }
    ]);
    renderHistoryLineChart(historyChartContainers[5], hours, [
        {
            key: "pressure_hpa",
            label: "Pressure",
            unit: "hPa",
            color: "#9b79b8"
        }
    ]);
    renderHistoryLineChart(historyChartContainers[6], hours, [
        {
            key: "solar_radiation_wm2",
            label: "Solar radiation",
            unit: "W/m²",
            color: "#dfa64c"
        }
    ]);
    renderHistoryHeatmap(hours);
    historyHeatmapPanel.hidden = false;
    historyHourDetails.hidden = true;
    historyStatus.textContent =
        `${hours.length} hourly records · ${day.date} · ${history.timezone}`;
    selectHistoryHour(0);
}

async function loadWeatherHistory() {
    if (!currentWeatherForHistory) {
        historyStatus.textContent = "Load current weather before requesting history.";
        return;
    }

    const selectedDate = historyDate.value;
    if (!selectedDate) {
        historyStatus.textContent = "Choose a date to view its weather history.";
        return;
    }
    if (selectedDate < historyDate.min || selectedDate > historyDate.max) {
        historyStatus.textContent =
            `Choose a date between ${historyDate.min} and ${historyDate.max}.`;
        return;
    }

    const button = document.getElementById("loadHistoryBtn");
    button.disabled = true;
    historyStatus.textContent = "Loading historical weather...";
    const params = new URLSearchParams({
        latitude: currentWeatherForHistory.latitude,
        longitude: currentWeatherForHistory.longitude,
        date: selectedDate
    });

    try {
        const history = await getApiResponse(`/history?${params}`);
        renderWeatherHistory(history);
        loadedHistoryLocation =
            `${currentWeatherForHistory.latitude},${currentWeatherForHistory.longitude}`;
    } catch (err) {
        historyStatus.textContent = `Historical weather unavailable: ${err.message}`;
        historyHoursTable.replaceChildren();
        historyChartContainers.forEach(container => container.replaceChildren());
        historyDayDetails.hidden = true;
        historyHourDetails.hidden = true;
        historyHeatmapPanel.hidden = true;
        historyHeatmap.replaceChildren();
    } finally {
        button.disabled = false;
    }
}

document.getElementById("loadHistoryBtn").addEventListener(
    "click",
    loadWeatherHistory
);
historyDate.addEventListener("change", function() {
    if (currentWeatherForHistory) {
        loadWeatherHistory();
    }
});
initializeHistoryDates();

function hideCitySuggestions() {
    citySuggestions.hidden = true;
    cityInput.setAttribute("aria-expanded", "false");
}

function showCitySuggestions(suggestions) {
    citySuggestions.replaceChildren();

    for (const suggestion of suggestions) {
        const option = document.createElement("button");
        option.type = "button";
        option.className = "city-suggestion";
        option.textContent = suggestion.label;
        option.addEventListener("click", async function() {
            cityInput.value = suggestion.query;
            selectedLocation =
                Number.isFinite(suggestion.latitude) &&
                Number.isFinite(suggestion.longitude)
                    ? {
                        name: suggestion.name,
                        latitude: suggestion.latitude,
                        longitude: suggestion.longitude
                    }
                    : null;
            hideCitySuggestions();
            liveForm.requestSubmit();
        });
        citySuggestions.appendChild(option);
    }

    citySuggestions.hidden = suggestions.length === 0;
    cityInput.setAttribute("aria-expanded", String(suggestions.length > 0));
}

cityInput.addEventListener("input", function() {
    const query = cityInput.value.trim();
    const requestId = ++suggestionRequest;
    selectedLocation = null;
    clearTimeout(suggestionTimer);

    if (!query) {
        hideCitySuggestions();
        liveWeatherStatus.textContent = "Type a city or area to see matches.";
        return;
    }

    liveWeatherStatus.textContent = query.length < 2
        ? "Type at least 2 letters to search places worldwide."
        : "Searching places worldwide...";
    suggestionTimer = setTimeout(async function() {
        try {
            const result = await getApiResponse(
                `/city-suggestions?query=${encodeURIComponent(query)}`
            );
            if (requestId !== suggestionRequest) {
                return;
            }

            showCitySuggestions(result.suggestions);
            liveWeatherStatus.textContent = result.suggestions.length
                ? "Choose a place from the list, then get its live weather."
                : "No suggestions found. Press Get live weather to try a direct lookup.";
        } catch (err) {
            if (requestId === suggestionRequest) {
                hideCitySuggestions();
                liveWeatherStatus.textContent =
                    `City suggestions could not be loaded: ${err.message}`;
            }
        }
    }, 250);
});

document.querySelectorAll(".city-shortcuts [data-city]").forEach(function(button) {
    button.addEventListener("click", function() {
        cityInput.value = button.dataset.city;
        selectedLocation = {
            name: button.dataset.city.split(",")[0].trim(),
            latitude: Number(button.dataset.latitude),
            longitude: Number(button.dataset.longitude)
        };
        hideCitySuggestions();
        liveForm.requestSubmit();
    });
});

cityInput.addEventListener("keydown", function(event) {
    if (event.key === "Escape") {
        hideCitySuggestions();
    } else if (event.key === "ArrowDown" && !citySuggestions.hidden) {
        const firstSuggestion = citySuggestions.querySelector("button");
        if (firstSuggestion) {
            event.preventDefault();
            firstSuggestion.focus();
        }
    }
});

document.addEventListener("click", function(event) {
    if (!liveForm.contains(event.target)) {
        hideCitySuggestions();
    }
});

form.addEventListener("submit", async function(event) {
    event.preventDefault();

    const button = document.getElementById("predictBtn");
    const humidity = Number(document.getElementById("humidity").value);
    error.textContent = "";

    if (humidity < 0 || humidity > 100) {
        error.textContent = "Humidity must be between 0 and 100%.";
        return;
    }

    const weatherData = {
        temperature: Number(document.getElementById("temperature").value),
        wind_speed: Number(document.getElementById("windSpeed").value),
        humidity: humidity / 100,
        precip_type: document.getElementById("precipType").value
    };

    button.disabled = true;
    button.textContent = "Getting forecast...";
    message.textContent = "Using the conditions you entered...";

    try {
        const result = await getApiResponse("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(weatherData)
        });

        showPrediction(
            result,
            "Estimate based on the weather conditions you entered."
        );
    } catch (err) {
        error.textContent = err.message;
        message.textContent = "The forecast could not be loaded.";
    } finally {
        button.disabled = false;
        button.textContent = "Get visibility forecast →";
    }
});

liveForm.addEventListener("submit", async function(event) {
    event.preventDefault();

    const button = document.getElementById("liveWeatherBtn");
    const city = cityInput.value.trim();
    error.textContent = "";
    hideCitySuggestions();

    if (!city) {
        liveWeatherStatus.textContent = "Enter a city name to look up current weather.";
        return;
    }

    button.disabled = true;
    button.textContent = "Looking up...";
    liveWeatherStatus.textContent = `Getting current weather for ${city}...`;
    const requestLocation = selectedLocation
        ? { ...selectedLocation }
        : null;
    lastLiveFetchAt = Date.now();

    try {
        const params = new URLSearchParams({ city });
        if (requestLocation) {
            params.set("latitude", requestLocation.latitude);
            params.set("longitude", requestLocation.longitude);
            params.set("location_name", requestLocation.name);
        }
        const result = await getApiResponse(`/live-weather?${params}`);

        lastLiveRequest = { city: result.city, location: requestLocation };
        currentWeatherForHistory = result;
        showLiveDashboard(result);
        document.getElementById("temperature").value = result.temperature;
        document.getElementById("windSpeed").value = result.wind_speed;
        document.getElementById("humidity").value = result.humidity;
        document.getElementById("precipType").value = result.precip_type;

        cityInput.value = result.city;
        showPrediction(
            result,
            `${result.weather_condition} in ${result.city}. Estimate uses current weather data.`,
            {
                visibility: result.api_visibility_km,
                precipitationType: result.precip_type,
                precipitationMm: result.precipitation_mm
            }
        );
        if (!liveDashboard.hidden) {
            const locationKey = `${result.latitude},${result.longitude}`;
            const refreshHistory = loadedHistoryLocation !== locationKey;
            await Promise.all([
                loadSevenDayForecast(result),
                refreshHistory ? loadWeatherHistory() : Promise.resolve()
            ]);
        }
        liveWeatherStatus.textContent = `Current weather loaded for ${result.city}.`;
    } catch (err) {
        liveWeatherStatus.textContent = `Could not load weather for ${city}: ${err.message}`;
    } finally {
        button.disabled = false;
        button.textContent = "Get live weather";
    }
});

openDashboardBtn.addEventListener("click", function() {
    document.body.classList.add("dashboard-open");
    appHeader.hidden = true;
    predictionPage.hidden = true;
    openDashboardBtn.hidden = true;
    liveDashboard.hidden = false;
    openDashboardBtn.setAttribute("aria-expanded", "true");

    if (!document.getElementById("liveWeatherBtn").disabled) {
        liveForm.requestSubmit();
    }
});

backToPredictionBtn.addEventListener("click", function() {
    document.body.classList.remove("dashboard-open");
    liveDashboard.hidden = true;
    appHeader.hidden = false;
    predictionPage.hidden = false;
    openDashboardBtn.hidden = false;
    openDashboardBtn.setAttribute("aria-expanded", "false");
});

setInterval(updateDashboardClock, 1000);
setInterval(function() {
    if (
        document.visibilityState === "visible" &&
        !liveDashboard.hidden &&
        !document.getElementById("liveWeatherBtn").disabled &&
        lastLiveRequest &&
        Date.now() - lastLiveFetchAt >= LIVE_REFRESH_INTERVAL &&
        cityInput.value.trim() === lastLiveRequest.city
    ) {
        selectedLocation = lastLiveRequest.location;
        liveForm.requestSubmit();
    }
}, 30 * 1000);
