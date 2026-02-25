import streamlit as st
import streamlit.components.v1 as components
import spacy
import networkx as nx
import community as community_louvain
from pyvis.network import Network
import pandas as pd
import os

from lib.utils import functions

st.set_page_config(page_title="Character Knowledge Graph", layout="wide", page_icon="📖")
st.title("📖 Book Character Relationship Analyzer")

import PyPDF2
from docx import Document
import io

uploaded_file = st.file_uploader("Upload a Book", type=["txt", "pdf", "docx"])

@st.cache_data(show_spinner=False)
def process_and_extract_text(text_content):
    # Save temp file for functions.ner (Spacy requires a filepath in the underlying func)
    temp_path = "/tmp/uploaded_book.txt"
    with open(temp_path, "w", encoding="utf-8", errors="ignore") as f:
        f.write(text_content)
        
    # Uses original lib/utils/functions.py logic exactly!
    book_doc = functions.ner(temp_path)
    sent_entity_df = functions.get_ne_list_per_sentence(book_doc)
    
    # Structure character lists
    sent_entity_df['character_entities'] = sent_entity_df['entities']
    sent_entity_df = sent_entity_df[sent_entity_df['character_entities'].map(len) > 0]
    sent_entity_df.reset_index(drop=True, inplace=True)
    
    # Create relationships
    relationship_df = functions.create_relationships(df=sent_entity_df, window_size=5)
    
    return sent_entity_df.astype(str), relationship_df

if uploaded_file is not None:
    # Determine file extension and extract text accordingly
    file_extension = uploaded_file.name.split('.')[-1].lower()
    
    with st.spinner(f"Extracting text from {file_extension.upper()} file..."):
        if file_extension == 'txt':
            text_content = uploaded_file.getvalue().decode("utf-8", errors="ignore")
            
        elif file_extension == 'pdf':
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(uploaded_file.getvalue()))
            text_content = ""
            for page in pdf_reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text_content += extracted + "\n"
                    
        elif file_extension == 'docx':
            doc = Document(io.BytesIO(uploaded_file.getvalue()))
            text_content = "\n".join([paragraph.text for paragraph in doc.paragraphs])
            
    with st.sidebar:
        st.header("⚙️ Graph Controls")
        st.markdown("Adjust these rendering settings instantly:")
        node_dist = st.slider("Node Spacing", min_value=100, max_value=800, value=350, step=50, help="Spreads characters out")
        spring_len = st.slider("Spring Length", min_value=100, max_value=800, value=300, step=50, help="Length of the relationships")
        gravity = st.slider("Gravity", min_value=0.01, max_value=0.3, value=0.05, step=0.01, help="Pulls the network to the center")
        
        analyze_btn = st.button("🚀 Analyze Book", use_container_width=True)
    
    if analyze_btn or st.session_state.get('analyzed'):
        st.session_state['analyzed'] = True
        
        st.write("### 🔍 Processing Execution Pipeline")
        
        with st.spinner("Extracting Entities and Building Datasets (Cached for speed)..."):
            sent_entity_df, relationship_df = process_and_extract_text(text_content)
            
        st.write("### 🕸️ Graph Construction")
        
        # Output DataFrame summaries just like Jupyter Notebook printouts!
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Extracted Sentences & Characters:**")
            
            display_df = sent_entity_df[['sentence', 'character_entities']].head(10).copy()
            display_df['sentence'] = display_df['sentence'].astype(str)
            st.dataframe(display_df, use_container_width=True)
        with col2:
            st.write("**Relationship Edges DataFrame:**")
            st.dataframe(relationship_df.head(10), use_container_width=True)

        # Graph Building
        G = nx.from_pandas_edgelist(
            relationship_df, 
            source='source', 
            target='target', 
            edge_attr='value', 
            create_using=nx.Graph()
        )
        
        if G.number_of_nodes() == 0:
            st.error("No valid relationships found.")
        else:
            st.success(f"Graph successfully constructed exactly like ipynb with {G.number_of_nodes()} characters and {G.number_of_edges()} relationships!")
            
            # Calculate Centralities
            degree_dict = nx.degree_centrality(G)
            betweenness_dict = nx.betweenness_centrality(G)
            nx.set_node_attributes(G, degree_dict, 'degree_centrality')
            nx.set_node_attributes(G, betweenness_dict, 'betweenness_centrality')
            
            # Calculate Communities
            try:
                partition = community_louvain.best_partition(G)
                nx.set_node_attributes(G, partition, 'group')
                st.write(f"**Detected Factions / Communities:** {len(set(partition.values()))}")
            except Exception:
                partition = {node: 0 for node in G.nodes()}
            
            # Render visual graph displaying ALL characters exactly as requested
            st.write("### 🌐 Interactive Character Network")
            with st.spinner("Rendering PyVis network visualization..."):
                net = Network(height="600px", width="100%", bgcolor="#ffffff", font_color="black")
                for node in G.nodes():
                    hover_info = f"<b>{node}</b><br>Degree Centrality: {degree_dict[node]:.3f}<br>Betweenness: {betweenness_dict[node]:.3f}<br>Group: {partition[node]}"
                    # Size based on degree so main chars are big but all are shown
                    node_size = (degree_dict[node] * 250) + 15
                    
                    font_config = {"size": 18, "color": "black", "face": "arial"}
                    net.add_node(node, label=str(node), title=hover_info, size=node_size, group=partition[node], font=font_config)
                    
                for u, v, data in G.edges(data=True):
                    width = data['value'] * 0.5
                    net.add_edge(u, v, value=data['value'], title=f"Interactions: {data['value']}", width=width)
                    
                # Physics configuration driven exclusively by our clean Streamlit UI (2-3 options)
                net.repulsion(
                    node_distance=node_dist, 
                    central_gravity=gravity, 
                    spring_length=spring_len, 
                    spring_strength=0.02, 
                    damping=0.09
                )
                
                net.save_graph('/tmp/streamlit_graph.html')
                with open('/tmp/streamlit_graph.html', 'r', encoding='utf-8') as f:
                    html_data = f.read()

                # ---- Custom JavaScript Zoom Injection ---- 
                # Vis.js doesn't natively hide nodes based on zoom level. 
                # We inject a custom JS script listener to hide small nodes when zooming out!
                zoom_script = """
                // Pre-sort all nodes by size so we know which are the top 15
                var sortedNodes = [];
                for (var nodeId in allNodes) {
                    sortedNodes.push(allNodes[nodeId]);
                }
                sortedNodes.sort(function(a, b) { return b.size - a.size; });
                
                // Keep track of exactly what the top 15 threshold size is
                var top15Threshold = 0;
                if (sortedNodes.length >= 15) {
                    top15Threshold = sortedNodes[14].size;
                }
                
                network.on("zoom", function (params) {
                    var scale = params.scale;
                    var updates = [];
                    
                    // The map's valid default zoom ranges typically from 0.15 (far out) to 1.5 (very close)
                    // We want: 
                    // scale < 0.25 -> show only top 15
                    // scale > 1.0 -> show absolutely everybody
                    // in between -> gradually show characters based on their size relative to scale
                    
                    var progress = (scale - 0.25) / (1.0 - 0.25);
                    if (progress < 0) progress = 0;
                    if (progress > 1) progress = 1;
                    
                    // The size threshold continuously drops as we zoom in (progress increases)
                    // At progress 0 (zoomed out), we only show nodes >= top15Threshold
                    // At progress 1 (zoomed in), we show nodes >= 0 size (everyone)
                    var currentSizeThreshold = top15Threshold * (1 - progress);
                    
                    for (var nodeId in allNodes) {
                        var node = allNodes[nodeId];
                        
                        // Condition to display: Be in the top 15 NO MATTER WHAT, *or* be bigger than the current sliding threshold
                        if (node.size >= top15Threshold || node.size >= currentSizeThreshold) {
                            updates.push({id: nodeId, hidden: false});
                        } else {
                            updates.push({id: nodeId, hidden: true});
                        }
                    }
                    nodes.update(updates);
                });
                
                // Trigger the zoom calculation immediately after the network loads
                setTimeout(function() {
                    network.emit("zoom", {scale: network.getScale()});
                }, 1000);
                """
                
                # We surgically inject this script directly into the PyVis underlying Javascript Engine
                html_data = html_data.replace('network = new vis.Network(container, data, options);', 
                                              'network = new vis.Network(container, data, options);\n' + zoom_script)

                components.html(html_data, height=650, scrolling=True)
