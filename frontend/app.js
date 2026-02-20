// moved out of index.html to avoid CSP/inlining issues
const apiBase = "/api";
let currentNetwork = null;

async function buildHandler() {
    console.log('build button clicked');
    const raw = document.getElementById('layerInput').value;
    console.log('raw input', raw);
    const layers = raw
        .split(',')
        .map(s => parseInt(s.trim()))
        .filter(n => !isNaN(n));
    console.log('parsed layers', layers);
    if (layers.length < 2) {
        alert('Please specify at least two layer sizes');
        return;
    }
    try {
        const res = await fetch(apiBase + '/build_network', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({layers})
        });
        if (!res.ok) {
            const text = await res.text();
            throw new Error(`HTTP ${res.status}: ${text}`);
        }
        const data = await res.json();
        console.log('build response', data);
        if (data.status === 'ok') {
            currentNetwork = data.network;
            drawNetwork(currentNetwork);
            document.getElementById('stepBtn').disabled = false;
            document.getElementById('runBtn').disabled = false;
        } else {
            alert('Error building network: ' + JSON.stringify(data));
        }
    } catch (e) {
        console.error('build_network failed', e);
        alert('Failed to build network: ' + e.message);
    }
}

async function stepHandler() {
    if (!currentNetwork) return;
    const res = await fetch(apiBase + '/train_step', { method: 'POST' });
    const data = await res.json();
    if (data.error !== undefined) {
        document.getElementById('errorDisplay').textContent =
            `last error: ${data.error.toFixed(4)}`;
    }
    const prev = data.previous_network || null;
    currentNetwork = data.network;
    drawNetwork(currentNetwork, prev);
}

async function runHandler() {
    if (!currentNetwork) return;
    const steps = parseInt(document.getElementById('stepsInput').value) || 100;
    const res = await fetch(apiBase + '/train_full?steps=' + steps, { method: 'POST' });
    const data = await res.json();
    if (data.error !== undefined) {
        document.getElementById('errorDisplay').textContent =
            `last error: ${data.error.toFixed(4)}`;
    }
    const prev = data.previous_network || null;
    currentNetwork = data.network;
    drawNetwork(currentNetwork, prev);
}

function drawNetwork(net, prevNet=null) {
    const svg = d3.select('#network');
    svg.selectAll('*').remove();
    if (!net) return;
    const layerSizes = net.layer_sizes;
    const weights = net.weights; // array of matrices
    const width = parseInt(svg.style('width'));
    const height = parseInt(svg.style('height'));
    const hSpacing = width / (layerSizes.length + 1);
    const nodes = [];
    const links = [];
    layerSizes.forEach((size, li) => {
        for (let ni = 0; ni < size; ni++) {
            nodes.push({id: `l${li}n${ni}`, layer: li, index: ni});
            if (li > 0) {
                for (let prev = 0; prev < layerSizes[li-1]; prev++) {
                    links.push({
                        source: `l${li-1}n${prev}`,
                        target: `l${li}n${ni}`,
                        weight: weights[li-1][ni][prev],
                        srcIndex: prev,
                        tgtIndex: ni
                    });
                }
            }
        }
    });
    if (prevNet) {
        const prevWeights = prevNet.weights;
        const prevLinks = [];
        layerSizes.forEach((size, li) => {
            if (li === 0) return;
            for (let ni = 0; ni < size; ni++) {
                for (let prev = 0; prev < layerSizes[li-1]; prev++) {
                    prevLinks.push({
                        source: `l${li-1}n${prev}`,
                        target: `l${li}n${ni}`,
                        weight: prevWeights[li-1][ni][prev]
                    });
                }
            }
        });
        svg.selectAll('.prev-link').data(prevLinks).enter()
            .append('line')
            .attr('class', 'prev-link')
            .attr('stroke', '#888')
            .attr('stroke-width', d => Math.max(0.5, Math.abs(d.weight) * 2))
            .attr('x1', d => { const src = nodes.find(n=>n.id===d.source); return ((src.layer + 1) * hSpacing); })
            .attr('y1', d => { const src = nodes.find(n=>n.id===d.source); return ((src.index + 1) * (height / (layerSizes[src.layer] + 1))); })
            .attr('x2', d => { const tgt = nodes.find(n=>n.id===d.target); return ((tgt.layer + 1) * hSpacing); })
            .attr('y2', d => { const tgt = nodes.find(n=>n.id===d.target); return ((tgt.index + 1) * (height / (layerSizes[tgt.layer] + 1))); });
    }
    const nodeSel = svg.selectAll('.node').data(nodes).enter()
        .append('g').attr('class', 'node')
        .attr('transform', d => {
            const x = (d.layer + 1) * hSpacing;
            const y = (d.index + 1) * (height / (layerSizes[d.layer] + 1));
            return `translate(${x},${y})`;
        });
    nodeSel.append('circle').attr('r', 10);
const linkSelection = svg.selectAll('.link').data(links).enter()
            .append('line')
            .attr('class', 'link')
            .attr('x1', d => { const src = nodes.find(n=>n.id===d.source); return ((src.layer + 1) * hSpacing); })
            .attr('y1', d => { const src = nodes.find(n=>n.id===d.source); return ((src.index + 1) * (height / (layerSizes[src.layer] + 1))); })
            .attr('x2', d => { const tgt = nodes.find(n=>n.id===d.target); return ((tgt.layer + 1) * hSpacing); })
            .attr('y2', d => { const tgt = nodes.find(n=>n.id===d.target); return ((tgt.index + 1) * (height / (layerSizes[tgt.layer] + 1))); })
            .attr('stroke-width', d => Math.max(1, Math.abs(d.weight) * 2))
            .attr('stroke', d => d.weight > 0 ? '#2a9d8f' : '#e76f51');
        // add weight text labels close to each link, offset perpendicular to avoid overlap
        const maxLayer = Math.max(...layerSizes);
        svg.selectAll('.link').each(function(d) {
            const line = d3.select(this);
            const x1 = +line.attr('x1');
            const y1 = +line.attr('y1');
            const x2 = +line.attr('x2');
            const y2 = +line.attr('y2');
            const mx = (x1 + x2) / 2;
            const my = (y1 + y2) / 2;
            const dx = x2 - x1;
            const dy = y2 - y1;
            const len = Math.sqrt(dx*dx + dy*dy) || 1;
            const ux = -dy / len;
            const uy = dx / len;
            // vertical shift based on difference in neuron indices
            const idxDiff = d.srcIndex - d.tgtIndex;
            const verticalOffset = idxDiff * (height / (maxLayer + 1)) * 0.2;
            svg.append('text')
                .attr('class', 'link-label')
                .attr('x', mx + ux * 14)
                .attr('y', my + uy * 14 + verticalOffset)
                .attr('font-size', '14px')
                .attr('font-weight', 'bold')
                .attr('fill', '#333')
                .attr('text-anchor', 'middle')
                .attr('alignment-baseline', 'middle')
                .text(d.weight.toFixed(2));
        });
}

// attach handlers after DOM is ready
window.addEventListener('DOMContentLoaded', () => {
    document.getElementById('buildBtn').addEventListener('click', buildHandler);
    document.getElementById('stepBtn').addEventListener('click', stepHandler);
    document.getElementById('runBtn').addEventListener('click', runHandler);
});
