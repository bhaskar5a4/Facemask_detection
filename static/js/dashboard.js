// ===== dashboard.js — Dashboard charts & live stats =====

function initWeeklyChart(data) {
    const ctx = document.getElementById('weeklyChart');
    if (!ctx) return;
    new Chart(ctx.getContext('2d'), {
        type: 'line',
        data: {
            labels: data.map(d => d.day_label),
            datasets: [
                {
                    label: 'Violations',
                    data: data.map(d => d.violations),
                    borderColor: '#ef4444',
                    backgroundColor: 'rgba(239,68,68,0.1)',
                    fill: true, tension: 0.4, pointRadius: 5,
                    pointBackgroundColor: '#ef4444',
                },
                {
                    label: 'Compliance %',
                    data: data.map(d => d.compliance_rate),
                    borderColor: '#10b981',
                    backgroundColor: 'rgba(16,185,129,0.1)',
                    fill: true, tension: 0.4, pointRadius: 5,
                    pointBackgroundColor: '#10b981',
                    yAxisID: 'y1',
                }
            ]
        },
        options: {
            responsive: true,
            interaction: { mode: 'index', intersect: false },
            plugins: {
                legend: { labels: { color: '#e2e8f0', font: { family: 'Inter' } } }
            },
            scales: {
                x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } },
                y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' }, position: 'left' },
                y1: { ticks: { color: '#94a3b8' }, grid: { display: false }, position: 'right', min: 0, max: 100 }
            }
        }
    });
}

function startStatsPolling() {
    setInterval(async () => {
        try {
            const res = await fetch('/api/stats');
            const data = await res.json();
            const t = data.today;
            const el = (id) => document.getElementById(id);
            if (el('stat-total-faces')) el('stat-total-faces').textContent = t.total_faces;
            if (el('stat-with-mask')) el('stat-with-mask').textContent = t.with_mask;
            if (el('stat-without-mask')) el('stat-without-mask').textContent = t.without_mask;
            if (el('stat-incorrect-mask')) el('stat-incorrect-mask').textContent = t.incorrect_mask;
            if (el('stat-violations')) el('stat-violations').textContent = t.violations;
            if (el('stat-compliance')) el('stat-compliance').textContent = t.compliance_rate;
        } catch (e) { /* silent */ }
    }, 3000);
}
