# P17: Compressing 3D Gaussian Splatting — Project Context

Everything below is what was stated by the project owner. Nothing here is inferred. Where something is unknown, it is listed under "Not yet known".

## Course / Assignment
- Course: UCS532 sessional (Thapar Institute of Engineering and Technology, Patiala)
- Problem: **P17 "Compressing 3D Gaussian Splatting"**, tagged **Advanced**
- Format models: two sample proposals were shared (P52 test-time adaptation collapse; LDCT task-anchored validation)
  - CVPR format, gated phases, 7 weeks (Week 3 to Week 9) with a Week-6 checkpoint
- Working proposal doc: "Proposal Template: P17 Compressing 3D Gaussian Splatting" (finalised with teammate's name, "Template" dropped from the title)
- Separate doc "P17 Team Plan" holds the layman explanation and schedule
- Work starts the week after 2026-10-08

## Problem Statement (as given)
Design a **pruning-plus-quantisation scheme** and chart the **quality-versus-size frontier**.

Expected outcome:
- A **Pareto curve of PSNR vs on-disk size (MB)** on **two scenes**
- **At least 5x compression at under 1 dB PSNR loss**
- **Rendering FPS before and after** compression

Starting point given:
- Official 3DGS code **or** gsplat
- Mip-NeRF-360 **garden** and **bicycle** scenes, or own captures

## Team
- **Apoorv Singhal** (roll no. 1024030537)
  - Owns **GPU work**: training, evaluation, FPS measurement
  - Hardware: laptop with **RTX 4050 (6 GB VRAM)**, plus an Asus Zenbook with an NPU
- **Kritika Puri** (roll no. 1024030468)
  - Owns **compression code and analysis**
  - Hardware: Lenovo Ideapad

Team size: 2.

## Constraints to keep in mind
- 6 GB VRAM on the main GPU machine limits training resolution and Gaussian count
- 7-week timeline with a Week-6 checkpoint
- Deliverable is a Pareto curve plus FPS numbers, so the evaluation harness matters as much as the compression method

## Background of the project owner (relevant parts)
- B.Tech Computer Engineering student (2024–2028)
- ~5 years of Unity/C# experience; long-standing interest in graphics programming (OpenGL from scratch, planned Vulkan)
- Prefers an understated, direct style; dislikes excessive praise or filler

## Not yet known
- Which two scenes will be used (garden/bicycle vs own captures)
- Which codebase was chosen (official 3DGS vs gsplat)
- Implementation progress since 2026-10-08
- Specific pruning / quantisation methods selected
