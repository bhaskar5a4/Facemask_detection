// ===== reports.js — Report charts & interactions =====

function initHourlyChart(hourlyData) {
    const ctx = document.getElementById('hourlyChart');
    if (!ctx) return;
    const hours = Object.keys(hourlyData).sort();
    new Chart(ctx.getContext('2d'), {
        type: 'bar',
        data: {
            labels: hours.map(h => h + ':00'),
            datasets: [
                { label: 'With Mask', data: hours.map(h => hourlyData[h].with_mask), backgroundColor: '#10b981', borderRadius: 4 },
                { label: 'No Mask', data: hours.map(h => hourlyData[h].without_mask), backgroundColor: '#ef4444', borderRadius: 4 },
                { label: 'Incorrect', data: hours.map(h => hourlyData[h].incorrect_mask), backgroundColor: '#f59e0b', borderRadius: 4 },
            ]
        },
        options: {
            responsive: true,
            plugins: { legend: { labels: { color: '#e2e8f0', font: { family: 'Inter' } } } },
            scales: {
                x: { stacked: true, ticks: { color: '#94a3b8', maxRotation: 45 }, grid: { color: 'rgba(255,255,255,0.05)' } },
                y: { stacked: true, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } }
            }
        }
    });
}

function initWeeklyComplianceChart(data) {
    const ctx = document.getElementById('weeklyComplianceChart');
    if (!ctx) return;
    new Chart(ctx.getContext('2d'), {
        type: 'line',
        data: {
            labels: data.map(d => d.day_label),
            datasets: [{
                label: 'Compliance %',
                data: data.map(d => d.compliance_rate),
                borderColor: '#7c3aed',
                backgroundColor: 'rgba(124,58,237,0.1)',
                fill: true, tension: 0.4, pointRadius: 5,
                pointBackgroundColor: '#7c3aed',
            }]
        },
        options: {
            responsive: true,
            plugins: { legend: { labels: { color: '#e2e8f0' } } },
            scales: {
                x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } },
                y: { min: 0, max: 100, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } }
            }
        }
    });
}

function loadReport(date) {
    window.location.href = `/reports?date=${date}`;
}
