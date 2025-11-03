import streamlit as st
import time
from utils.pdf_processor import PDFProcessor
from models.summarizer import TextSummarizer

# Page configuration
st.set_page_config(
    page_title="PDF Summarization Tool",
    page_icon="📄",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .summary-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin-bottom: 20px;
    }
    .stProgress > div > div > div > div {
        background-color: #1f77b4;
    }
    .success-message {
        color: #28a745;
        font-weight: bold;
    }
    .error-message {
        color: #dc3545;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_summarizer(model_name):
    """Cache the summarizer to avoid reloading on every interaction"""
    return TextSummarizer(model_name)

@st.cache_data
def process_pdf(uploaded_file):
    """Cache PDF processing to avoid reprocessing the same file"""
    pdf_processor = PDFProcessor()
    return pdf_processor.extract_text_from_pdf(uploaded_file)

def main():
    st.markdown('<h1 class="main-header">📄 PDF Summarization Tool</h1>', unsafe_allow_html=True)
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model selection
        model_options = {
            "BART (Recommended)": "facebook/bart-large-cnn",
            "T5-Small": "t5-small",
            "T5-Base": "t5-base",
            "PEGASUS": "google/pegasus-xsum",
            "DistilBART": "sshleifer/distilbart-cnn-12-6"
        }
        selected_model = st.selectbox(
            "Choose Summarization Model",
            list(model_options.keys()),
            index=0,
            help="BART is recommended for most use cases. T5 models work well for shorter documents."
        )
        
        # Summary length
        summary_length = st.slider(
            "Summary Length (words)",
            min_value=50,
            max_value=500,
            value=150,
            step=50,
            help="Approximate number of words in the final summary"
        )
        
        # Advanced options
        with st.expander("Advanced Options"):
            min_length = st.slider(
                "Minimum Summary Length",
                min_value=10,
                max_value=100,
                value=30,
                step=10,
                help="Minimum number of words in the summary"
            )
            
            # Removed do_sample option since it's not supported by all models
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload PDF Document")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type="pdf",
            help="Upload a PDF document to generate a summary"
        )
        
        if uploaded_file is not None:
            # Display file info
            file_size = uploaded_file.size / 1024  # KB
            st.info(f"📄 **File:** {uploaded_file.name} | **Size:** {file_size:.1f} KB")
            
            # Process PDF
            with st.spinner("Extracting text from PDF..."):
                extracted_text = process_pdf(uploaded_file)
            
            if extracted_text:
                st.success("✅ Text extracted successfully!")
                
                # Display text metrics
                word_count = len(extracted_text.split())
                char_count = len(extracted_text)
                
                col_meta1, col_meta2 = st.columns(2)
                with col_meta1:
                    st.metric("Word Count", f"{word_count:,}")
                with col_meta2:
                    st.metric("Character Count", f"{char_count:,}")
                
                # Display text preview
                with st.expander("📋 View Extracted Text Preview"):
                    preview = extracted_text[:1000] + "..." if len(extracted_text) > 1000 else extracted_text
                    st.text_area("Text Preview", preview, height=200, label_visibility="collapsed")
                
                # Generate summary button
                if st.button("🚀 Generate Summary", type="primary", use_container_width=True):
                    with st.spinner("Generating summary..."):
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        try:
                            # Initialize summarizer
                            status_text.text("Loading model...")
                            summarizer = load_summarizer(model_options[selected_model])
                            progress_bar.progress(25)
                            
                            # Generate summary
                            status_text.text("Generating summary...")
                            summary = summarizer.summarize_text(
                                extracted_text,
                                max_length=summary_length,
                                min_length=min_length
                            )
                            progress_bar.progress(100)
                            
                            # Check if summarization was successful
                            if summary.startswith("Summarization failed:"):
                                st.error(f"❌ {summary}")
                            else:
                                # Display summary
                                with col2:
                                    st.subheader("📝 Generated Summary")
                                    st.markdown('<div class="summary-box">', unsafe_allow_html=True)
                                    st.write(summary)
                                    st.markdown('</div>', unsafe_allow_html=True)
                                    
                                    # Summary metrics
                                    col_sum1, col_sum2, col_sum3 = st.columns(3)
                                    with col_sum1:
                                        st.metric("Original Words", f"{word_count:,}")
                                    with col_sum2:
                                        summary_word_count = len(summary.split())
                                        st.metric("Summary Words", f"{summary_word_count:,}")
                                    with col_sum3:
                                        if word_count > 0:
                                            compression = (1 - summary_word_count / word_count) * 100
                                            st.metric("Compression", f"{compression:.1f}%")
                                        else:
                                            st.metric("Compression", "N/A")
                                    
                                    # Download option
                                    st.download_button(
                                        label="📥 Download Summary",
                                        data=summary,
                                        file_name=f"summary_{uploaded_file.name.split('.')[0]}.txt",
                                        mime="text/plain",
                                        use_container_width=True
                                    )
                                    
                                    st.success("✅ Summary generated successfully!")
                        
                        except Exception as e:
                            st.error(f"❌ Error generating summary: {str(e)}")
                            st.info("💡 Try using a different model or reducing the document size.")
                            
                        finally:
                            progress_bar.empty()
                            status_text.empty()
            else:
                st.error("❌ Failed to extract text from PDF. The file might be scanned, encrypted, or contain no text.")
                st.info("💡 Try using a PDF with selectable text rather than scanned images.")

    # Instructions and information
    with st.expander("ℹ️ How to Use & Tips"):
        st.markdown("""
        ## How to Use:
        1. **Upload** a PDF document using the file uploader
        2. **Configure** the summarization settings in the sidebar
        3. **Click** the 'Generate Summary' button
        4. **View** and **download** the generated summary
        
        ## Tips for Best Results:
        - **For long documents**: Use BART model as it handles long texts better
        - **For technical content**: T5 models might perform better
        - **Document quality**: Ensure your PDF has selectable text (not scanned images)
        - **Summary length**: Adjust based on your needs (longer isn't always better)
        
        ## Troubleshooting:
        - If you get errors, try a different model
        - For very long documents, consider splitting them first
        - Ensure your PDF isn't password protected or scanned
        """)

    # Model information
    with st.expander("🤖 Model Information"):
        st.markdown("""
        ### Available Models:
        
        **BART (facebook/bart-large-cnn)**:
        - Recommended for most use cases
        - Handles long documents well
        - Good balance between speed and quality
        
        **T5-Small (t5-small)**:
        - Faster but less accurate
        - Good for shorter documents
        - Smaller memory footprint
        
        **T5-Base (t5-base)**:
        - Better quality than T5-Small
        - Moderate resource requirements
        - Good for technical content
        
        **PEGASUS (google/pegasus-xsum)**:
        - Optimized for abstractive summarization
        - Good for news articles and formal content
        - May be slower than other options
        
        **DistilBART (sshleifer/distilbart-cnn-12-6)**:
        - Faster version of BART
        - Good for quick summaries
        - Slightly lower quality than full BART
        """)

if __name__ == "__main__":
    main()