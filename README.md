# Least Squares Module (for Mitsuba3)

## 📌 Overview

This project provides a **Least Squares module** integrated with the rendering engine **Mitsuba 3**.
It is designed to support optimization or fitting tasks within rendering workflows.

---

## 📂 Project Structure

```
/source/least_square
```

The core implementation of the Least Squares module is located in the directory above.

---

## ⚙️ Installation

To build and install the module, run the following commands:
All custom cuda operation and parallalization is in source/least_square

```bash
cd source/least_square
python setup_ls.py install
```

Make sure your Python environment is properly configured before running the installation.

---

## Engine Dependency

This project is built on top of:

* **Mitsuba3 Renderer**

  * GitHub: https://github.com/mitsuba-renderer/mitsuba3

Ensure that Mitsuba3 is installed and properly configured prior to using this module.

---

## Usage

After installation, the Least Squares module can be used within the Mitsuba3 pipeline.
Typical use cases include:

* Parameter optimization in rendering
* Numerical optimization tasks integrated into rendering workflows

---

