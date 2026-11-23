# Hubble RAG Agent

A question-answering assistant about the Hubble Space Telescope — Albert School, Generative AI I, final project.

An LLM agent (LangGraph + OpenRouter) answers from ~500 ESA/Hubble press releases (RAG: FAISS + BM25),
the SIMBAD astronomy database, and two deterministic astropy tools. Every answer is cited, or the agent says "I don't know".

The code arrives block by block through our Push Desk (one block per member, each reviewed by the next).
