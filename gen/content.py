"""Synthetic content for the 15 document types (+ out-of-scope).

Each generator returns a `doc` dict that format renderers turn into PDF/DOCX/XLSX/
image/email etc.  Every type has 4 layout variants: 0-2 appear in training, 3 is held
out so the test set contains layouts the local model has never seen.

doc keys:
  header   list[str]   issuer lines (bank / company / authority)
  title    str
  subtitle list[str]
  kv       list[(label, value)]
  tables   list[{"header": [...], "rows": [[...]]}]
  paras    list[str]   running text (clauses, opinions)
  footer   list[str]
  card     bool        render as a small ID card (photo of a card) when imaged
"""
from datetime import timedelta

from .util import CARDS, MON3, MONTHS, R, inr


def D(**kw):
    d = dict(header=[], title="", subtitle=[], kv=[], tables=[], paras=[], footer=[], card=False)
    d.update(kw)
    return d


def _fy(r):
    y = r.randint(2017, 2024)
    return y, f"{y}-{str(y + 1)[2:]}"


# ------------------------------------------------------------------ 1 bank statement
NARR = ["UPI/DR/{n}/SWIGGY/YESB/payment", "UPI/CR/{n}/RAHUL S/SBIN/rent share",
        "NEFT CR-{ifsc}-{emp}-SALARY {mon}", "ATM WDL {city} {n4}", "IMPS/P2A/{n}/MOTHER",
        "ACH D- BAJAJ FINANCE LTD-EMI {n4}", "POS {card4}XXXX DMART {city}", "INT.PD:{d1} TO {d2}",
        "CHQ DEP {n6} CLG", "BIL/ONL/{n}/TATA POWER", "NACH-DR-LIC OF INDIA-{n4}",
        "UPI/DR/{n}/ZOMATO/HDFC", "SI-SIP HDFC MUTUAL FUND {n4}", "CASH DEPOSIT SELF",
        "UPI/DR/{n}/AMAZON PAY", "FD INTEREST CR {n6}", "MAB CHARGES", "GST ON CHARGES"]


def _narr(r, ifsc, emp, city):
    t = r.choice(NARR)
    return t.format(n=r.digits(12), n4=r.digits(4), n6=r.digits(6), ifsc=ifsc, emp=emp.upper()[:22],
                    mon=r.choice(MON3).upper(), city=city.upper(), card4=r.digits(4),
                    d1="01-03-2024", d2="31-03-2024")


def bank_statement(r: R, v: int):
    bank, code = r.bank()
    city = r.city()
    name = r.name()
    ifsc = r.ifsc(code)
    emp = r.company()
    n = r.randint(12, 55)
    bal = r.r.uniform(5_000, 4_00_000)
    open_bal = bal
    rows = []
    d = r.date(2019, 2024)
    for i in range(n):
        amt = r.r.uniform(50, 60_000)
        cr = r.chance(0.3)
        bal = bal + amt if cr else max(bal - amt, 0)
        d = d + timedelta(days=r.randint(0, 3))
        ds = r.fmt_date(d, 0)
        narr = _narr(r, ifsc, emp, city[0])
        if v == 0:
            rows.append([ds, narr, r.digits(6) if r.chance(.3) else "", "" if cr else inr(amt), inr(amt) if cr else "", inr(bal)])
        elif v == 1:
            rows.append([ds, ds, narr, "" if cr else inr(amt), inr(amt) if cr else "", inr(bal)])
        elif v == 2:
            rows.append([ds, narr, inr(amt), "Cr" if cr else "Dr", inr(bal)])
        else:
            rows.append([str(i + 1), ds, narr[:28], inr(amt), "CR" if cr else "DR", inr(bal)])
    hdr_branch = [bank, f"Branch: {r.f.street_name()}, {city[0]}", f"IFSC: {ifsc}  MICR: {r.digits(9)}"]
    acct = r.account()
    period = f"{r.fmt_date(r.date(2019, 2024), 0)} to {r.fmt_date(r.date(2019, 2024), 0)}"
    if v == 0:
        return D(header=hdr_branch, title="STATEMENT OF ACCOUNT",
                 kv=[("Account Name", name), ("Account Number", acct), ("Account Type", r.choice(["Savings", "Current", "Salary"])),
                     ("IFSC Code", ifsc), ("Address", r.address(city)), ("Statement Period", period)],
                 tables=[{"header": ["Date", "Narration", "Chq./Ref.No.", "Withdrawal Amt.", "Deposit Amt.", "Closing Balance"], "rows": rows}],
                 footer=[f"Opening Balance: {inr(open_bal)}", f"Closing Balance: {inr(bal)}",
                         "This is a computer generated statement and does not require signature."])
    if v == 1:
        return D(header=[bank, city[0]], title="Account Statement",
                 kv=[("Customer ID", r.digits(8)), ("A/c No", acct), ("Name", name), ("Currency", "INR"),
                     ("Nominee", r.choice(["Registered", "Not Registered"])), ("Period", period)],
                 tables=[{"header": ["Txn Date", "Value Date", "Description", "Debit", "Credit", "Balance"], "rows": rows}],
                 footer=["Customer Care: 1800 1234 " + r.digits(3), "Please verify all entries and report discrepancies within 15 days."])
    if v == 2:
        return D(header=hdr_branch, title=f"e-Statement for the period {period}",
                 kv=[("Account Holder", name), ("Account No.", acct), ("Branch", city[0])],
                 subtitle=[f"Summary - Opening Balance: {inr(open_bal)} | Total Debits: {inr(r.r.uniform(1e4, 3e5))} | "
                           f"Total Credits: {inr(r.r.uniform(1e4, 3e5))} | Closing Balance: {inr(bal)}"],
                 tables=[{"header": ["Date", "Particulars", "Amount", "Dr/Cr", "Balance"], "rows": rows}])
    return D(header=[bank.upper(), "Passbook / Account Ledger"], title="Transaction History",
             kv=[("Holder", name), ("Ledger Folio", acct), ("Balance B/F", inr(open_bal))],
             tables=[{"header": ["Sl", "Date", "Remarks", "Amount (Rs.)", "Dr/Cr", "Running Total"], "rows": rows}],
             footer=["Balance C/F " + inr(bal)])


# ------------------------------------------------------------------ 2 legal contract
def _parties(r):
    return r.name(), r.address(), r.name(), r.address()


def legal_contract(r: R, v: int):
    city = r.city()
    d = r.date()
    day = f"{d.day}th day of {MONTHS[d.month - 1]} {d.year}"
    a, aa, b, ba = _parties(r)
    bank, _ = r.bank()
    amt = inr(r.r.uniform(1e5, 5e7))
    gov = [f"This Agreement shall be governed by and construed in accordance with the laws of India and the courts at {city[0]} shall have exclusive jurisdiction.",
           "Any dispute arising out of this Agreement shall be referred to arbitration under the Arbitration and Conciliation Act, 1996.",
           "IN WITNESS WHEREOF the parties hereto have set their hands on the day, month and year first above written."]
    if v == 0:
        clauses = [f"This LOAN AGREEMENT is made and executed at {city[0]} on this {day} BETWEEN {a}, residing at {aa} (hereinafter referred to as the \"Borrower\") AND {bank}, a banking company (hereinafter referred to as the \"Lender\").",
                   "1. DEFINITIONS AND INTERPRETATION. In this Agreement, unless the context otherwise requires, the capitalised terms shall have the meanings assigned to them herein.",
                   f"2. AMOUNT OF LOAN. The Lender agrees to lend and the Borrower agrees to borrow a sum of Rs. {amt} on the terms and conditions set out herein.",
                   f"3. INTEREST. The loan shall carry interest at the rate of {r.randint(8, 16)}.{r.randint(0, 9)}% per annum, payable monthly.",
                   f"4. REPAYMENT. The Borrower shall repay the loan in {r.choice([60, 84, 120, 180, 240])} equated monthly instalments.",
                   "5. EVENTS OF DEFAULT. Non-payment of any instalment on the due date shall constitute an event of default.",
                   "6. SECURITY. The loan shall be secured as specified in Schedule II."]
        title = "LOAN AGREEMENT"
    elif v == 1:
        clauses = [f"This LEAVE AND LICENSE AGREEMENT is made at {city[0]} on {day} BETWEEN {a}, residing at {aa}, hereinafter called the LICENSOR, AND {b}, residing at {ba}, hereinafter called the LICENSEE.",
                   f"WHEREAS the Licensor is the owner of Flat No. {r.randint(101, 1504)} in the building known as {r.f.last_name()} Heights (the \"said premises\").",
                   f"1. The Licensor grants leave and license to the Licensee to occupy the said premises for a period of 11 months commencing from {r.fmt_date(d, 1)}.",
                   f"2. The Licensee shall pay a monthly compensation of Rs. {inr(r.r.uniform(8e3, 9e4))} and an interest-free refundable security deposit of Rs. {inr(r.r.uniform(5e4, 5e5))}.",
                   "3. The Licensee shall not sub-let or part with possession of the said premises.",
                   "4. Either party may terminate this agreement by giving one month's notice in writing."]
        title = "LEAVE AND LICENSE AGREEMENT"
    elif v == 2:
        co1, co2 = r.company(), r.company()
        kind = r.choice(["NON-DISCLOSURE AGREEMENT", "SERVICE AGREEMENT", "MASTER SERVICES AGREEMENT"])
        clauses = [f"This {kind.title()} (the \"Agreement\") is entered into on {day} by and between {co1} (the \"Company\") and {co2} (the \"Service Provider\").",
                   "WHEREAS the parties wish to set out the terms on which services will be provided and confidential information exchanged; NOW THEREFORE the parties agree as follows:",
                   "1. Confidential Information means all non-public information disclosed by either party.",
                   "2. Term and Termination. This Agreement shall remain in force for a period of three years unless terminated earlier.",
                   "3. Indemnification. Each party shall indemnify the other against losses arising from breach of this Agreement.",
                   "4. Limitation of Liability. Neither party shall be liable for indirect or consequential damages."]
        title = kind
    else:
        kind = r.choice(["DEED OF GUARANTEE", "DEED OF HYPOTHECATION"])
        clauses = [f"THIS {kind} is made at {city[0]} on {day} by {a}, residing at {aa} (the \"Guarantor\"/\"Hypothecator\") in favour of {bank} (the \"Bank\").",
                   f"In consideration of the Bank granting credit facilities aggregating Rs. {amt} to {r.company()} (the \"Principal Debtor\"), the Guarantor hereby irrevocably and unconditionally guarantees due repayment.",
                   "The Hypothecator hereby hypothecates by way of first charge all stocks, book debts and movable assets, present and future, to the Bank.",
                   "This shall be a continuing guarantee and shall not be affected by any change in the constitution of the Principal Debtor.",
                   "The liability of the Guarantor shall be co-extensive with that of the Principal Debtor."]
        title = kind
    return D(title=title, subtitle=[r.choice(["", "(On Non-Judicial Stamp Paper of Rs. 500)", "ORIGINAL"])],
             paras=clauses + gov, footer=[f"Signed: {a}", f"Signed: {b}", f"Witness 1: {r.name()}", f"Witness 2: {r.name()}"])


# ------------------------------------------------------------------ 3 proof of identity (no address)
def proof_of_identity(r: R, v: int):
    name, dob = r.name(), r.dob()
    if v == 0:   # Aadhaar front
        return D(card=True, header=["भारत सरकार", "Government of India"],
                 kv=[("", name), ("जन्म तिथि / DOB", r.fmt_date(dob, 0)), ("", r.choice(["पुरुष / MALE", "महिला / FEMALE"]))],
                 title=r.aadhaar(), footer=[r.choice(["मेरा आधार, मेरी पहचान", "Aadhaar - Aam Aadmi ka Adhikar"])])
    if v == 1:   # PAN card
        return D(card=True, header=["आयकर विभाग  INCOME TAX DEPARTMENT", "भारत सरकार  GOVT. OF INDIA"],
                 title="Permanent Account Number Card",
                 kv=[("PAN", r.pan()), ("Name", name.upper()), ("Father's Name", r.male_name().upper()),
                     ("Date of Birth", r.fmt_date(dob, 0))], footer=["Signature"])
    if v == 2:   # passport data page
        sur, giv = name.split()[-1].upper(), " ".join(name.split()[:-1]).upper()
        pno = r.passport_no()
        city = r.city()
        return D(card=True, header=["भारत गणराज्य  REPUBLIC OF INDIA"], title="PASSPORT",
                 kv=[("Type", "P"), ("Country Code", "IND"), ("Passport No.", pno), ("Surname", sur), ("Given Name(s)", giv),
                     ("Nationality", "INDIAN"), ("Sex", r.choice(["M", "F"])), ("Date of Birth", r.fmt_date(dob, 0)),
                     ("Place of Birth", city[0].upper()), ("Place of Issue", city[0].upper()),
                     ("Date of Issue", r.fmt_date(r.date(2014, 2022), 0)), ("Date of Expiry", r.fmt_date(r.date(2025, 2032), 0))],
                 footer=[f"P<IND{sur}<<{giv.replace(' ', '<')}".ljust(44, "<")[:44],
                         f"{pno}<{r.digits(1)}IND{dob.strftime('%y%m%d')}{r.digits(1)}M{r.digits(7)}".ljust(44, "<")[:44]])
    # 3 (held out): e-PAN document
    return D(header=["Income Tax Department", "Government of India"], title="e-Permanent Account Number (e-PAN) Card",
             kv=[("Permanent Account Number", r.pan()), ("Name", name), ("Father's Name", r.male_name()),
                 ("Date of Birth / Incorporation", r.fmt_date(dob, 0)), ("Date of Allotment", r.fmt_date(r.date(2018, 2024), 0))],
             paras=["This is an electronically generated e-PAN card. The QR code contains the photograph and signature of the PAN holder."],
             footer=["Protean eGov Technologies Limited / UTIITSL"])


# ------------------------------------------------------------------ 4 proof of address (address visible)
def proof_of_address(r: R, v: int):
    name = r.name()
    city = r.city()
    addr = r.address(city)
    rel = f"S/O: {r.male_name()}" if r.chance(.6) else f"W/O: {r.male_name()}"
    if v == 0:   # Aadhaar back
        return D(card=True, header=["भारतीय विशिष्ट पहचान प्राधिकरण", "Unique Identification Authority of India"],
                 kv=[("Address", f"{rel}, {addr}")], title=r.aadhaar(),
                 footer=["1947", "help@uidai.gov.in", "www.uidai.gov.in"])
    if v == 1:   # voter ID (front + back) or passport last page
        if r.chance(.6):
            return D(card=True, header=["ELECTION COMMISSION OF INDIA", "ELECTOR PHOTO IDENTITY CARD"],
                     kv=[("EPIC No.", r.epic()), ("Name", name), ("Father's Name", r.male_name()), ("Sex", r.choice(["Male", "Female"])),
                         ("Age as on 01.01.2019", str(r.randint(19, 70))), ("Address", addr),
                         ("Assembly Constituency", f"{r.randint(1, 280)} - {r.f.last_name()}")],
                     footer=["Electoral Registration Officer", f"Date: {r.fmt_date(r.date(), 0)}"])
        return D(card=True, header=["REPUBLIC OF INDIA"],
                 kv=[("Name of Father / Legal Guardian", r.male_name().upper()), ("Name of Mother", r.f.name_female().upper()),
                     ("Name of Spouse", r.name().upper()), ("Address", addr.upper()),
                     ("Old Passport No. with Date and Place of Issue", r.passport_no()), ("File No.", r.letters(2) + r.digits(10))])
    if v == 2:   # driving licence
        return D(card=True, header=["Indian Union Driving Licence", f"Issued by Government of {city[1]}"],
                 kv=[("DL No.", r.dl_no(city[2])), ("Valid Till", r.fmt_date(r.date(2026, 2040), 0)), ("Name", name),
                     ("S/D/W of", r.male_name()), ("Add", addr), ("Date of Birth", r.fmt_date(r.dob(), 0)),
                     ("Blood Group", r.choice(["A+", "B+", "O+", "AB+", "U"])), ("COV", r.choice(["LMV", "MCWG, LMV", "LMV-NT"]))],
                 footer=["Signature / Thumb impression of Holder"])
    # 3 (held out): e-Aadhaar letter - has name, DOB AND address -> address rule says PoA
    return D(header=["Unique Identification Authority of India", "Government of India"],
             title="Aadhaar - e-Aadhaar letter",
             kv=[("Enrolment No.", f"{r.digits(4)}/{r.digits(5)}/{r.digits(5)}"), ("To", name), ("", rel), ("", addr),
                 ("Mobile", "XXXXXX" + r.digits(4)), ("Your Aadhaar No.", r.aadhaar()), ("VID", " ".join(r.digits(4) for _ in range(4))),
                 ("Download Date", r.fmt_date(r.date(2020, 2024), 0)), ("DOB", r.fmt_date(r.dob(), 0))],
             paras=["Aadhaar is a proof of identity, not of citizenship.", "Aadhaar is valid throughout the country.",
                    "Keep your mobile number and email ID updated in Aadhaar."])


# ------------------------------------------------------------------ 5 loan application
def _blank(r, v):
    return v if r.chance(.8) else "________________"


def loan_application(r: R, v: int):
    bank, _ = r.bank()
    name = r.name()
    city = r.city()
    applicant = [("Name of Applicant", _blank(r, name)), ("Date of Birth", _blank(r, r.fmt_date(r.dob()))),
                 ("PAN", _blank(r, r.pan())), ("Mobile No.", "9" + r.digits(9)), ("E-mail", r.f.email()),
                 ("Residential Address", _blank(r, r.address(city))), ("Years at current address", str(r.randint(1, 20)))]
    emp = [("Employer / Business Name", r.company()), ("Designation", r.f.job()[:30]),
           ("Gross Monthly Income (Rs.)", r.amount(2e4, 5e5, False))]
    decl = ["DECLARATION: I/We declare that all the particulars and information given in this application form are true, correct and complete, and that they shall form the basis of any loan the Bank may decide to grant me/us.",
            "I/We authorise the Bank to make references and enquiries, including with credit information companies (CIBIL), relevant to this application."]
    if v == 0:
        return D(header=[bank], title="HOME LOAN APPLICATION FORM", subtitle=["Affix recent photograph of applicant and co-applicant"],
                 kv=applicant + emp + [("Loan Amount Required (Rs.)", r.amount(1e6, 2e7, False)), ("Tenure (months)", str(r.choice([120, 180, 240, 300]))),
                                       ("Purpose of Loan", r.choice(["Purchase of flat", "Construction", "Balance transfer", "Plot + construction"])),
                                       ("Property Address", r.address(city)), ("Co-Applicant Name", r.name()), ("Relationship with Applicant", r.choice(["Spouse", "Father", "Mother"]))],
                 paras=decl, footer=["Signature of Applicant", "Signature of Co-Applicant", "Place: " + city[0], "For Bank use only: Application No. " + r.digits(8)])
    if v == 1:
        return D(header=[bank, "Retail Assets Division"], title="PERSONAL LOAN APPLICATION",
                 kv=applicant + emp + [("Loan amount applied for", r.amount(5e4, 4e6, False)), ("Repayment mode", r.choice(["NACH", "ECS", "Standing Instruction"])),
                                       ("Purpose", r.choice(["Wedding", "Medical", "Travel", "Home renovation", "Debt consolidation"]))],
                 tables=[{"header": ["Existing Loan Type", "Lender", "EMI (Rs.)", "Outstanding (Rs.)"],
                          "rows": [[r.choice(["Car loan", "Home loan", "Credit card EMI"]), r.bank()[0], r.amount(2e3, 6e4, False), r.amount(5e4, 4e6, False)] for _ in range(r.randint(0, 3))]}],
                 paras=decl, footer=["Applicant's Signature", "Date: " + r.fmt_date(r.date())])
    if v == 2:
        co = r.company()
        return D(header=[bank, "MSME / SME Business Banking"], title="Application for Business Loan",
                 kv=[("Name of the Enterprise", co), ("Constitution of business", r.choice(["Proprietorship", "Partnership", "Private Limited Company", "LLP"])),
                     ("Udyam Registration No.", f"UDYAM-{city[2]}-{r.digits(2)}-{r.digits(7)}"), ("GSTIN", r.gstin(city[3])),
                     ("Annual Turnover (Rs. lakh)", str(r.randint(20, 5000))), ("Facility requested", r.choice(["Term Loan", "Cash Credit", "Overdraft", "Working capital"])),
                     ("Amount of loan requested (Rs.)", r.amount(5e5, 5e7, False)), ("Promoter / Director", name), ("Business address", r.address(city))],
                 paras=decl, footer=["Signature of Authorised Signatory with seal"])
    # 3 held out: vehicle loan customer information sheet
    return D(header=[bank], title="Vehicle Loan - Customer Information Sheet",
             kv=applicant[:5] + [("Make / Model of vehicle", r.choice(["Maruti Swift VXI", "Hyundai Creta SX", "Tata Nexon EV", "Honda City ZX", "Mahindra XUV700"])),
                                 ("Ex-showroom price (Rs.)", r.amount(5e5, 2.5e6, False)), ("Dealer name", r.f.last_name() + " Motors"),
                                 ("Finance amount sought (Rs.)", r.amount(3e5, 2e6, False)), ("Margin money (Rs.)", r.amount(5e4, 5e5, False)),
                                 ("Tenure", f"{r.choice([36, 48, 60, 84])} months")],
             paras=["I hereby apply for finance for the vehicle described above and confirm the information is correct."],
             footer=["Customer signature"])


# ------------------------------------------------------------------ 6 salary slip
def salary_slip(r: R, v: int):
    co = r.company()
    city = r.city()
    mon = f"{r.choice(MONTHS)} {r.randint(2018, 2024)}"
    basic = r.r.uniform(15_000, 2_00_000)
    earn = [("Basic", basic), ("HRA", basic * .4), ("Special Allowance", basic * r.r.uniform(.2, .8)),
            ("Conveyance Allowance", 1600), ("Medical Allowance", 1250)]
    ded = [("Provident Fund", basic * .12), ("Professional Tax", 200), ("Income Tax (TDS)", basic * r.r.uniform(.02, .2))]
    if r.chance(.3):
        ded.append(("ESI", basic * .0075))
    g = sum(x for _, x in earn)
    t = sum(x for _, x in ded)
    rows = []
    for i in range(max(len(earn), len(ded))):
        e = earn[i] if i < len(earn) else ("", None)
        dd = ded[i] if i < len(ded) else ("", None)
        rows.append([e[0], inr(e[1]) if e[1] else "", dd[0], inr(dd[1]) if dd[1] else ""])
    emp = [("Employee Name", r.name()), ("Employee ID", r.letters(2) + r.digits(5)), ("Designation", r.f.job()[:30]),
           ("Department", r.choice(["Finance", "Engineering", "Sales", "Operations", "HR"])),
           ("Date of Joining", r.fmt_date(r.date(2010, 2023))), ("PAN", r.pan()), ("UAN", "10" + r.digits(10)),
           ("Bank A/c No.", r.account()), ("Days Paid", str(r.randint(26, 31))), ("LOP Days", str(r.choice([0, 0, 0, 1, 2])))]
    if v == 0:
        return D(header=[co, r.address(city)], title=f"Payslip for the month of {mon}", kv=emp,
                 tables=[{"header": ["Earnings", "Amount (Rs.)", "Deductions", "Amount (Rs.)"], "rows": rows + [["Gross Earnings", inr(g), "Total Deductions", inr(t)]]}],
                 footer=[f"Net Pay: Rs. {inr(g - t)}", "This is a system generated payslip and does not require a signature."])
    if v == 1:
        return D(header=[co], title=f"Salary Slip - {mon}", kv=emp[:6] + [("Pay Period", mon)],
                 tables=[{"header": ["Component", "Earnings", "Component", "Deductions"], "rows": rows}],
                 footer=[f"Gross Salary: {inr(g)}", f"Net Salary Payable: {inr(g - t)}", f"Employer PF contribution: {inr(basic * .12)}"])
    if v == 2:
        gb = [["Basic Pay", inr(basic)], ["Grade Pay", inr(r.choice([2400, 4200, 4600, 5400, 6600]))], ["DA", inr(basic * .42)], ["TA", inr(3600)], ["HRA", inr(basic * .24)]]
        gd = [["GPF", inr(basic * .1)], ["CGEGIS", "60.00"], ["Income Tax", inr(basic * .05)], ["Licence Fee", "0.00"]]
        return D(header=["Government of " + city[1], "Office of the " + r.choice(["Executive Engineer", "District Collector", "Principal Accountant General"])],
                 title=f"PAY SLIP FOR {mon.upper()}",
                 kv=[("Name", r.name()), ("Designation", r.choice(["Section Officer", "Assistant", "Junior Engineer", "Teacher"])),
                     ("Pay Band", r.choice(["PB-1", "PB-2", "PB-3", "Level 6", "Level 8"])), ("Treasury Code", r.digits(4))],
                 tables=[{"header": ["Pay & Allowances", "Amount"], "rows": gb}, {"header": ["Deductions", "Amount"], "rows": gd}],
                 footer=[f"Net Amount Credited: {inr(g - t)}", "Drawing and Disbursing Officer"])
    # 3 held out: remuneration statement
    return D(header=[co], title=f"Remuneration Statement | {mon}",
             kv=[("Associate", r.name()), ("Associate No.", r.digits(6)), ("Role", r.f.job()[:30]), ("Location", city[0])],
             tables=[{"header": ["Head", "This Month"], "rows": [["Fixed Pay", inr(g * .8)], ["Variable Pay", inr(g * .2)],
                                                                  ["Statutory Deductions", inr(t)], ["Take Home", inr(g - t)]]}],
             footer=["Amount transferred to your registered bank account."])


# ------------------------------------------------------------------ 7 ITR
def itr(r: R, v: int):
    y, fy = _fy(r)
    ay = f"{y + 1}-{str(y + 2)[2:]}"
    name, pan = r.name(), r.pan()
    city = r.city()
    gti = r.r.uniform(3e5, 5e7)
    ded = min(gti * .1, 1.5e5 + r.r.uniform(0, 1e5))
    ti = gti - ded
    tax = max(ti * .2 - 1.2e5, 0)
    if v == 0:
        return D(header=["INDIAN INCOME TAX RETURN ACKNOWLEDGEMENT"], title=f"Assessment Year {ay}",
                 subtitle=["[Where the data of the Return of Income in Form ITR-1 (SAHAJ), ITR-2, ITR-3, ITR-4 (SUGAM), ITR-5, ITR-6, ITR-7 filed and verified]"],
                 kv=[("PAN", pan), ("Name", name), ("Address", r.address(city)), ("Status", "Individual"),
                     ("Form Number", r.choice(["ITR-1", "ITR-2", "ITR-3", "ITR-4"])), ("e-Filing Acknowledgement Number", r.digits(15)),
                     ("Date of filing", r.fmt_date(r.date(y + 1, y + 1), 0))],
                 tables=[{"header": ["Particulars", "Amount (Rs.)"], "rows": [["Current Year business loss, if any", "0"], ["Total Income", inr(ti, False)],
                                                                             ["Book Profit under MAT", "0"], ["Net tax payable", inr(tax, False)],
                                                                             ["Interest and Fee Payable", "0"], ["Taxes Paid", inr(tax, False)], ["(+) Tax Payable /(-) Refundable", "0"]]}],
                 footer=["This return has been digitally signed / verified electronically", "Income Tax Department"])
    if v == 1:
        return D(header=["INDIAN INCOME TAX RETURN", "[For Individuals, HUFs and Firms (other than LLP) having total income up to Rs.50 lakh and income from Business and Profession computed under sections 44AD, 44ADA or 44AE]"],
                 title="FORM ITR-4 SUGAM", subtitle=[f"Assessment Year {ay}"],
                 kv=[("Part A - General Information", ""), ("PAN", pan), ("Name", name), ("Aadhaar Number", r.aadhaar()),
                     ("Filed u/s", r.choice(["139(1) - On or before due date", "139(4) - Belated"])), ("Nature of employment", r.choice(["Others", "Not Applicable"]))],
                 tables=[{"header": ["Part B - Gross Total Income", "Amount"], "rows": [["B1 Income from Business (Schedule BP)", inr(gti * .7, False)],
                                                                                         ["B2 Income from Salary", inr(gti * .2, False)], ["B4 Income from Other Sources", inr(gti * .1, False)],
                                                                                         ["B5 Gross Total Income", inr(gti, False)]]},
                         {"header": ["Part C - Deductions and Total Taxable Income", "Amount"], "rows": [["80C", inr(ded, False)], ["Total Income", inr(ti, False)]]}],
                 footer=["Verification: I solemnly declare that to the best of my knowledge and belief, the information given in the return is correct and complete."])
    if v == 2:
        return D(header=["Income Tax Department, Centralized Processing Center, Bengaluru"],
                 title="Intimation under section 143(1) of the Income-tax Act, 1961",
                 kv=[("PAN", pan), ("Name", name), ("Assessment Year", ay), ("Acknowledgement No.", r.digits(15)),
                     ("Return filed on", r.fmt_date(r.date(y + 1, y + 1), 0))],
                 tables=[{"header": ["Particulars", "As provided by taxpayer", "As computed under section 143(1)"],
                          "rows": [["Gross Total Income", inr(gti, False), inr(gti, False)], ["Total Deductions under Chapter VI-A", inr(ded, False), inr(ded, False)],
                                   ["Total Income", inr(ti, False), inr(ti, False)], ["Tax payable", inr(tax, False), inr(tax, False)], ["Refund", "0", "0"]]}],
                 footer=["This is a computer generated intimation and does not require signature."])
    # 3 held out: computation of income prepared by a CA
    return D(header=[f"{r.f.last_name()} & Associates, Chartered Accountants"], title="Computation of Total Income",
             kv=[("Name of Assessee", name), ("PAN", pan), ("Previous Year", fy), ("Assessment Year", ay), ("Status", "Resident Individual")],
             tables=[{"header": ["Head of Income", "Rs."], "rows": [["Income from Salary", inr(gti * .6, False)], ["Income from House Property", inr(gti * .1, False)],
                                                                    ["Income from Other Sources", inr(gti * .3, False)], ["Gross Total Income", inr(gti, False)],
                                                                    ["Less: Deductions under Chapter VI-A (80C, 80D)", inr(ded, False)], ["Total Income", inr(ti, False)],
                                                                    ["Tax on Total Income", inr(tax, False)], ["Rebate u/s 87A", "0"], ["Health & Education Cess @4%", inr(tax * .04, False)]]}])


# ------------------------------------------------------------------ 8 property & collateral
def _schedule(r, city):
    return (f"All that piece and parcel of Flat No. {r.randint(101, 1504)}, admeasuring {r.randint(450, 2400)} sq. ft. built-up area, "
            f"Survey No. {r.randint(10, 999)}/{r.randint(1, 9)}, Village {r.f.last_name()}, Taluka {r.f.last_name()}, District {city[0]}, "
            f"bounded on the East by {r.choice(['road', 'plot no. ' + r.digits(2)])}, West by {r.choice(['nala', 'open plot'])}, North by {r.f.last_name()} property, South by internal road.")


def property_doc(r: R, v: int):
    city = r.city()
    if v == 0:
        a, b = r.name(), r.name()
        d = r.date()
        return D(title="SALE DEED", subtitle=[r.choice(["", "(Deed of Absolute Sale)"])],
                 paras=[f"THIS DEED OF ABSOLUTE SALE is made and executed on this {d.day} day of {MONTHS[d.month - 1]}, {d.year} at {city[0]}",
                        f"BY: {a}, residing at {r.address(city)} (hereinafter called the VENDOR) IN FAVOUR OF: {b}, residing at {r.address(city)} (hereinafter called the VENDEE / PURCHASER).",
                        "WHEREAS the Vendor is the absolute owner in possession of the property more fully described in the Schedule hereunder, having acquired the same under a registered sale deed.",
                        f"NOW THIS DEED WITNESSETH that in consideration of a sum of Rs. {inr(r.r.uniform(2e6, 3e7))} paid by the Vendee, the Vendor hereby conveys, sells and transfers the Schedule Property.",
                        "SCHEDULE OF PROPERTY: " + _schedule(r, city),
                        f"Stamp duty of Rs. {inr(r.r.uniform(1e5, 2e6))} paid vide e-challan. Registered at the office of the Sub-Registrar, {city[0]}, as Document No. {r.digits(4)}/{d.year}, Book I."],
                 footer=["VENDOR", "VENDEE", "WITNESSES: 1. " + r.name() + "  2. " + r.name()])
    if v == 1:
        fmv = r.r.uniform(2e6, 5e7)
        return D(header=[f"{r.name()}, B.E. (Civil), Govt. Approved Valuer", f"Registration No. CAT-I/{r.digits(4)}"],
                 title="VALUATION REPORT", subtitle=["(Immovable Property)"],
                 kv=[("Purpose of valuation", f"For bank loan purpose - {r.bank()[0]}"), ("Name of the owner", r.name()),
                     ("Location of property", r.address(city)), ("Land area (sq. ft.)", str(r.randint(500, 5000))),
                     ("Built-up area (sq. ft.)", str(r.randint(400, 4000))), ("Guideline value (Rs.)", inr(fmv * .7)),
                     ("Fair Market Value (Rs.)", inr(fmv)), ("Realizable Value (Rs.)", inr(fmv * .9)), ("Distress Sale Value (Rs.)", inr(fmv * .75))],
                 paras=["I hereby certify that I have inspected the property and the valuation has been done to the best of my knowledge and belief."],
                 footer=["Signature of Valuer with seal", "Date of inspection: " + r.fmt_date(r.date())])
    if v == 2:
        return D(header=[f"{r.name()}, Advocate, High Court"], title="REPORT ON TITLE",
                 subtitle=[f"To: The Branch Manager, {r.bank()[0]}, {city[0]}"],
                 paras=[f"Sub: Legal scrutiny report in respect of property owned by {r.name()}.",
                        "1. Flow of title: The property was originally owned by " + r.name() + " who sold it by a registered sale deed to the present owner.",
                        "2. Search in the office of the Sub-Registrar for the last 30 years reveals no encumbrance on the property.",
                        "3. SCHEDULE: " + _schedule(r, city),
                        "4. Opinion: The owner has a clear and marketable title and the property may be accepted for creation of equitable mortgage."],
                 footer=["Advocate & Panel Lawyer"])
    # 3 held out: encumbrance certificate
    return D(header=[f"Registration Department, Government of {city[1]}"], title="ENCUMBRANCE CERTIFICATE",
             subtitle=["Form No. 15"],
             kv=[("Applicant", r.name()), ("Period of search", f"01-01-{r.randint(1990, 2005)} to {r.fmt_date(r.date(2022, 2024), 0)}"),
                 ("Property", _schedule(r, city)[:160])],
             tables=[{"header": ["Sl", "Document No.", "Date of execution", "Nature of Document", "Executant", "Claimant"],
                      "rows": [[str(i + 1), f"{r.digits(4)}/{r.randint(1995, 2023)}", r.fmt_date(r.date(), 0),
                                r.choice(["Sale Deed", "Mortgage by deposit of title deeds", "Release Deed", "Gift Settlement"]), r.name(), r.name()] for i in range(r.randint(1, 5))]}],
             footer=["Sub-Registrar"])


# ------------------------------------------------------------------ 9 credit card application
def cc_application(r: R, v: int):
    bank, _ = r.bank()
    name = r.name()
    city = r.city()
    base = [("Full Name", name), ("Name to be printed on card (max 19 characters)", name.upper()[:19]),
            ("Date of Birth", r.fmt_date(r.dob())), ("PAN", r.pan()), ("Mobile", "9" + r.digits(9)), ("E-mail", r.f.email()),
            ("Residence Address", r.address(city)), ("Occupation", r.choice(["Salaried", "Self-employed professional", "Self-employed business"])),
            ("Annual Income (Rs.)", r.amount(3e5, 5e6, False)), ("Company Name", r.company())]
    if v == 0:
        return D(header=[bank], title="CREDIT CARD APPLICATION FORM",
                 kv=[("Card Type", bank.split()[0] + " " + r.choice(CARDS) + " Credit Card")] + base +
                    [("Do you hold any other credit card?", r.choice(["Yes", "No"])), ("Add-on Card required", r.choice(["Yes", "No"])),
                     ("Statement delivery", r.choice(["E-mail", "Physical"]))],
                 paras=["I have read and understood the Most Important Terms and Conditions (MITC) and agree to abide by them.",
                        "I authorise the Bank to verify the information and obtain my credit report from credit bureaus."],
                 footer=["Signature of Applicant", "Sourcing code: " + r.letters(3) + r.digits(5)])
    if v == 1:
        return D(header=[bank, "Cards Division"], title=f"Application for {bank} Credit Card",
                 kv=[("Credit Card Variant", r.choice(CARDS))] + base + [("Preferred billing cycle date", str(r.choice([5, 12, 18, 25]))),
                                                                        ("Auto-debit (Standing Instruction)", r.choice(["Total amount due", "Minimum amount due", "Not opted"]))],
                 footer=["Applicant signature", "Date: " + r.fmt_date(r.date())])
    if v == 2:
        cob = r.choice(["IRCTC SBI Card", "Amazon Pay ICICI Card", "Flipkart Axis Bank Card", "Swiggy HDFC Bank Card", "BPCL SBI Card"])
        return D(header=[cob], title="Card Application - Customer Information Form",
                 kv=base[:8] + [("Co-brand membership ID", r.digits(10)), ("Card delivery address", r.choice(["Residence", "Office"]))],
                 paras=["Joining fee and annual fee as per the schedule of charges. Credit limit will be assigned at the sole discretion of the issuer."],
                 footer=["Customer signature"])
    # 3 held out: pre-approved offer acceptance
    return D(header=[bank], title="Pre-approved Credit Card Offer - Acceptance Form",
             kv=[("Application Reference No.", r.letters(2) + r.digits(10)), ("Customer Name", name),
                 ("Card applied for", r.choice(CARDS) + " Card"), ("Offer validity", r.fmt_date(r.date(2023, 2025))),
                 ("Communication address", r.address(city)), ("Existing relationship (A/c No.)", r.account())],
             paras=["I accept the pre-approved card offer and request issuance of the card. I confirm KYC details on record are current."],
             footer=["Signature"])


# ------------------------------------------------------------------ 10 credit card statement
MERCH = ["AMAZON PAY INDIA", "FLIPKART INTERNET", "SWIGGY", "ZOMATO LTD", "MAKEMYTRIP", "IRCTC", "BIGBASKET",
         "UBER INDIA", "RELIANCE RETAIL", "APOLLO PHARMACY", "INDIAN OIL", "NETFLIX.COM", "MYNTRA", "PVR CINEMAS"]


def cc_statement(r: R, v: int):
    bank, _ = r.bank()
    name = r.name()
    lim = r.r.uniform(5e4, 1e6)
    due = r.r.uniform(1e3, lim * .8)
    rows = []
    for _ in range(r.randint(6, 30)):
        amt = r.r.uniform(100, 40_000)
        rows.append([r.fmt_date(r.date(2019, 2024), 0), f"{r.choice(MERCH)} {r.city()[0].upper()}", inr(amt), r.choice(["", "", "", "Cr"])])
    summary = [("Card Number", r.card_masked()), ("Statement Date", r.fmt_date(r.date(2019, 2024), 0)),
               ("Payment Due Date", r.fmt_date(r.date(2019, 2024), 0)), ("Total Amount Due", inr(due)),
               ("Minimum Amount Due", inr(due * .05)), ("Credit Limit", inr(lim, False)),
               ("Available Credit Limit", inr(lim - due)), ("Cash Limit", inr(lim * .4, False))]
    if v == 0:
        return D(header=[bank, f"{r.choice(CARDS)} Credit Card"], title="Credit Card Statement", kv=[("Name", name)] + summary,
                 tables=[{"header": ["Date", "Transaction Details", "Amount (Rs.)", "Cr/Dr"], "rows": rows}],
                 footer=[f"Reward Points - Opening: {r.randint(0, 9000)} Earned: {r.randint(0, 900)} Redeemed: 0",
                         "Paying only the minimum amount due every month will result in finance charges."])
    if v == 1:
        return D(header=[bank], title=f"Statement of Account - {r.choice(CARDS)} Credit Card",
                 kv=[("Cardholder", name)] + summary[:3],
                 tables=[{"header": ["Previous Balance", "Payments/Credits", "Purchases/Debits", "Finance Charges", "Total Dues"],
                          "rows": [[inr(due * .7), inr(due * .6), inr(due * .85), inr(r.r.uniform(0, 900)), inr(due)]]},
                         {"header": ["Date", "Transaction Description", "Amount"], "rows": [x[:3] for x in rows]}],
                 footer=["Minimum Amount Due: " + inr(due * .05)])
    if v == 2:
        return D(header=[bank], title=f"Your {r.choice(CARDS)} Credit Card e-Statement",
                 paras=[f"Dear {name}, your credit card statement for the billing period is ready.",
                        f"Total Amount Due: Rs. {inr(due)} | Minimum Amount Due: Rs. {inr(due * .05)} | Payment Due Date: {r.fmt_date(r.date(2019, 2024), 1)}",
                        "Pay using the mobile app, net banking or auto-debit to avoid late payment charges."],
                 kv=summary[:2], tables=[{"header": ["Date", "Details", "Amount"], "rows": [x[:3] for x in rows[:8]]}])
    # 3 held out: monthly billing summary with different vocabulary
    return D(header=[bank.upper()], title="Card Account - Monthly Billing Summary",
             kv=[("Member", name), ("Card ending", r.digits(4)), ("Outstanding as on", r.fmt_date(r.date(2019, 2024), 1)),
                 ("Min. Due", inr(due * .05)), ("Pay by", r.fmt_date(r.date(2019, 2024), 1)), ("Spends this cycle", inr(due * .9)),
                 ("EMI conversions", inr(r.r.uniform(0, 2e4)))],
             tables=[{"header": ["Posted", "Merchant", "Rs."], "rows": [x[:3] for x in rows]}])


# ------------------------------------------------------------------ 11/12 marksheets
SUB10 = [("101", "ENGLISH LANG & LIT."), ("002", "HINDI COURSE-A"), ("041", "MATHEMATICS STANDARD"), ("086", "SCIENCE"),
         ("087", "SOCIAL SCIENCE"), ("402", "INFORMATION TECHNOLOGY")]
SUB12_SCI = [("301", "ENGLISH CORE"), ("042", "PHYSICS"), ("043", "CHEMISTRY"), ("041", "MATHEMATICS"), ("083", "COMPUTER SCIENCE"), ("048", "PHYSICAL EDUCATION")]
SUB12_BIO = [("301", "ENGLISH CORE"), ("042", "PHYSICS"), ("043", "CHEMISTRY"), ("044", "BIOLOGY"), ("048", "PHYSICAL EDUCATION")]
SUB12_COM = [("301", "ENGLISH CORE"), ("055", "ACCOUNTANCY"), ("054", "BUSINESS STUDIES"), ("030", "ECONOMICS"), ("041", "MATHEMATICS")]


def _marks_rows(r, subs, cols=5):
    rows = []
    for code, s in subs:
        th, ia = r.randint(35, 80), r.randint(12, 20)
        tot = th + ia
        g = "A1" if tot >= 91 else "A2" if tot >= 81 else "B1" if tot >= 71 else "B2" if tot >= 61 else "C1"
        rows.append([code, s, str(th), str(ia), str(tot), g][:cols] if cols != 4 else [s, str(th), str(tot), g])
    return rows


def _student(r):
    return [("Roll No.", r.digits(8)), ("Candidate Name", r.name().upper()), ("Mother's Name", r.f.name_female().upper()),
            ("Father's / Guardian's Name", r.male_name().upper()), ("Date of Birth", r.fmt_date(r.date(1995, 2008), 0)),
            ("School", f"{r.randint(10000, 99999)} {r.f.last_name().upper()} PUBLIC SCHOOL {r.city()[0].upper()}")]


def class10(r: R, v: int):
    y = r.randint(2010, 2023)
    if v == 0:
        return D(header=["CENTRAL BOARD OF SECONDARY EDUCATION"], title="Marks Statement cum Certificate",
                 subtitle=[f"SECONDARY SCHOOL EXAMINATION, {y}", "(Class X)"], kv=_student(r),
                 tables=[{"header": ["Sub Code", "Subject", "Theory", "IA / Practical", "Total", "Positional Grade"], "rows": _marks_rows(r, SUB10, 6)}],
                 footer=["Result: PASS", f"Delhi, Dated: {r.fmt_date(r.date(y, y), 0)}", "Controller of Examinations"])
    if v == 1:
        subs = [("01", "FIRST LANGUAGE MARATHI"), ("15", "SECOND LANGUAGE HINDI"), ("17", "THIRD LANGUAGE ENGLISH"),
                ("71", "MATHEMATICS"), ("72", "SCIENCE & TECHNOLOGY"), ("73", "SOCIAL SCIENCES")]
        return D(header=["MAHARASHTRA STATE BOARD OF SECONDARY AND HIGHER SECONDARY EDUCATION, PUNE"],
                 title="SECONDARY SCHOOL CERTIFICATE EXAMINATION (S.S.C.)", subtitle=["Statement of Marks", f"March {y}"],
                 kv=_student(r)[:5] + [("Seat No.", r.letters(1) + r.digits(6)), ("Divisional Board", r.choice(["Pune", "Mumbai", "Nagpur", "Kolhapur"]))],
                 tables=[{"header": ["Code", "Subject", "Marks Obtained", "Out of"], "rows": [[c, s, str(r.randint(45, 98)), "100"] for c, s in subs]}],
                 footer=[f"Percentage: {r.randint(55, 97)}.{r.randint(0, 9)}%", "Result: PASS - DISTINCTION" if r.chance(.4) else "Result: PASS"])
    if v == 2:
        board = r.choice([("BOARD OF SECONDARY EDUCATION, RAJASTHAN", "SECONDARY EXAMINATION"),
                          ("BIHAR SCHOOL EXAMINATION BOARD", "ANNUAL SECONDARY SCHOOL EXAMINATION (MATRIC)"),
                          ("PUNJAB SCHOOL EDUCATION BOARD", "MATRICULATION EXAMINATION"),
                          ("BOARD OF SECONDARY EDUCATION, MADHYA PRADESH", "HIGH SCHOOL CERTIFICATE EXAMINATION (CLASS 10th)")])
        return D(header=[board[0]], title=board[1], subtitle=[f"Main Examination {y}", "Mark Sheet"], kv=_student(r),
                 tables=[{"header": ["Subject", "Theory", "Total", "Grade"], "rows": _marks_rows(r, SUB10[:5] + [("09", "SANSKRIT")], 4)}],
                 footer=["Division: FIRST", "Secretary"])
    # 3 held out: ICSE
    subs = [("ENG", "ENGLISH"), ("HIN", "HINDI"), ("HCG", "HISTORY CIVICS & GEOGRAPHY"), ("MAT", "MATHEMATICS"),
            ("SCI", "SCIENCE (PHYSICS, CHEMISTRY, BIOLOGY)"), ("CTA", "COMPUTER APPLICATIONS")]
    return D(header=["COUNCIL FOR THE INDIAN SCHOOL CERTIFICATE EXAMINATIONS, NEW DELHI"],
             title="INDIAN CERTIFICATE OF SECONDARY EDUCATION EXAMINATION", subtitle=[f"YEAR {y}", "STATEMENT OF MARKS (ICSE)"],
             kv=_student(r)[:2] + [("Unique ID", r.digits(7)), ("Index No.", "T" + r.digits(7))],
             tables=[{"header": ["Subject", "Marks"], "rows": [[s, str(r.randint(55, 99))] for _, s in subs]}],
             footer=["Pass Certificate awarded", "Chief Executive & Secretary"])


def class12(r: R, v: int):
    y = r.randint(2010, 2023)
    subs = r.choice([SUB12_SCI, SUB12_BIO, SUB12_COM])
    if v == 0:
        return D(header=["CENTRAL BOARD OF SECONDARY EDUCATION"], title="Marks Statement cum Certificate",
                 subtitle=[f"SENIOR SCHOOL CERTIFICATE EXAMINATION, {y}", "(Class XII)"], kv=_student(r),
                 tables=[{"header": ["Sub Code", "Subject", "Theory", "Practical", "Total", "Positional Grade"], "rows": _marks_rows(r, subs, 6)}],
                 footer=["Result: PASS", f"Delhi, Dated: {r.fmt_date(r.date(y, y), 0)}", "Controller of Examinations"])
    if v == 1:
        stream = r.choice(["SCIENCE", "COMMERCE", "ARTS"])
        return D(header=["MAHARASHTRA STATE BOARD OF SECONDARY AND HIGHER SECONDARY EDUCATION, PUNE"],
                 title="HIGHER SECONDARY CERTIFICATE EXAMINATION (H.S.C.)", subtitle=["Statement of Marks", f"February {y}", f"Stream: {stream}"],
                 kv=_student(r)[:5] + [("Seat No.", r.letters(1) + r.digits(6))],
                 tables=[{"header": ["Code", "Subject", "Marks Obtained", "Out of"], "rows": [[c, s, str(r.randint(45, 98)), "100"] for c, s in subs]}],
                 footer=[f"Percentage: {r.randint(55, 97)}.{r.randint(0, 9)}%", "Result: PASS"])
    if v == 2:
        board = r.choice([("BOARD OF INTERMEDIATE EDUCATION, TELANGANA", "INTERMEDIATE PUBLIC EXAMINATION - SECOND YEAR"),
                          ("BIHAR SCHOOL EXAMINATION BOARD", "INTERMEDIATE (ANNUAL) EXAMINATION"),
                          ("BOARD OF SECONDARY EDUCATION, RAJASTHAN", "SENIOR SECONDARY EXAMINATION"),
                          ("BOARD OF SECONDARY EDUCATION, MADHYA PRADESH", "HIGHER SECONDARY SCHOOL CERTIFICATE EXAMINATION (CLASS 12th)")])
        return D(header=[board[0]], title=board[1], subtitle=[f"Main Examination {y}", "Mark Sheet"], kv=_student(r),
                 tables=[{"header": ["Subject", "Theory", "Total", "Grade"], "rows": _marks_rows(r, subs, 4)}],
                 footer=["Division: FIRST", "Secretary"])
    # 3 held out: ISC (same council as ICSE!)
    return D(header=["COUNCIL FOR THE INDIAN SCHOOL CERTIFICATE EXAMINATIONS, NEW DELHI"],
             title="INDIAN SCHOOL CERTIFICATE EXAMINATION", subtitle=[f"YEAR {y}", "STATEMENT OF MARKS (ISC)"],
             kv=_student(r)[:2] + [("Unique ID", r.digits(7)), ("Index No.", "T" + r.digits(7))],
             tables=[{"header": ["Subject", "Marks"], "rows": [[s, str(r.randint(55, 99))] for _, s in subs]}],
             footer=["Pass Certificate awarded", "Chief Executive & Secretary"])


# ------------------------------------------------------------------ 13 company constitution & BR
def company_const(r: R, v: int):
    city = r.city()
    co = r.company(r.choice(["Private Limited", "Limited"])).upper()
    if v == 0:
        cap = r.choice([1e5, 1e6, 5e6, 1e7])
        return D(header=["THE COMPANIES ACT, 2013", "COMPANY LIMITED BY SHARES"], title=f"MEMORANDUM OF ASSOCIATION OF {co}",
                 paras=[f"1. The name of the company is {co}.",
                        f"2. The registered office of the company will be situated in the State of {city[1]}.",
                        "3. (a) The objects to be pursued by the company on its incorporation are: to carry on the business of " +
                        r.choice(["software development and IT enabled services", "manufacturing and trading of textiles", "logistics and warehousing", "real estate development"]) + ".",
                        "(b) Matters which are necessary for furtherance of the objects specified in clause 3(a) are as follows: ...",
                        "4. The liability of the member(s) is limited and this liability is limited to the amount unpaid, if any, on the shares held by them.",
                        f"5. The Share Capital of the Company is Rs. {inr(cap, False)} divided into {int(cap / 10)} Equity Shares of Rs. 10 each."],
                 tables=[{"header": ["Name, address, description and occupation of subscribers", "Number of shares taken", "Signature", "Witness"],
                          "rows": [[f"{r.name()}, {r.address(city)[:40]}, Business", str(r.randint(1000, 50000)), "Sd/-", "Sd/-"] for _ in range(2)]}])
    if v == 1:
        return D(header=["GOVERNMENT OF INDIA", "MINISTRY OF CORPORATE AFFAIRS", "Central Registration Centre"],
                 title="Certificate of Incorporation",
                 subtitle=["[Pursuant to sub-section (2) of section 7 and sub-section (1) of section 8 of the Companies Act, 2013 (18 of 2013) and rule 18 of the Companies (Incorporation) Rules, 2014]"],
                 paras=[f"I hereby certify that {co} is incorporated on this {r.fmt_date(r.date(), 3)} under the Companies Act, 2013 (18 of 2013) and that the company is limited by shares.",
                        f"The Corporate Identity Number (CIN) of the company is {r.cin(city[2])}.",
                        f"The Permanent Account Number (PAN) of the company is {r.pan('C')}.", f"The Tax Deduction and Collection Account Number (TAN) of the company is {r.letters(4)}{r.digits(5)}{r.letters(1)}."],
                 footer=[f"Given under my hand at Manesar this {r.fmt_date(r.date(), 3)}", "Registrar of Companies", "Mailing Address as per record available in Registrar of Companies office: " + r.address(city)])
    if v == 2:
        bank, _ = r.bank()
        dname = r.name()
        return D(title=f"CERTIFIED TRUE COPY OF THE RESOLUTION PASSED AT THE MEETING OF THE BOARD OF DIRECTORS OF {co} HELD ON {r.fmt_date(r.date(), 3).upper()} AT THE REGISTERED OFFICE OF THE COMPANY",
                 paras=[f"RESOLVED THAT pursuant to the provisions of Section 179(3) and Section 180(1)(c) of the Companies Act, 2013, consent of the Board be and is hereby accorded to avail credit facilities up to Rs. {inr(r.r.uniform(1e6, 5e8), False)} from {bank}.",
                        f"RESOLVED FURTHER THAT Mr./Ms. {dname}, Director (DIN: {r.din()}), be and is hereby authorised to sign and execute the loan agreement, hypothecation deed and other documents and to affix the common seal of the Company.",
                        "RESOLVED FURTHER THAT a certified copy of this resolution be furnished to the Bank."],
                 footer=[f"For {co}", "Director", f"DIN: {r.din()}", f"CIN: {r.cin(city[2])}"])
    # 3 held out: articles of association
    return D(header=["THE COMPANIES ACT, 2013", "(PRIVATE COMPANY LIMITED BY SHARES)"], title=f"ARTICLES OF ASSOCIATION OF {co}",
             paras=["The regulations contained in Table F in Schedule I to the Companies Act, 2013 shall apply to the Company except as modified herein.",
                    "INTERPRETATION: 'The Act' means the Companies Act, 2013; 'the Board' means the Board of Directors of the Company.",
                    "SHARE CAPITAL AND VARIATION OF RIGHTS: The authorised share capital of the Company shall be as per clause V of the Memorandum.",
                    "TRANSFER AND TRANSMISSION OF SHARES: No share shall be transferred to a person who is not a member so long as a member is willing to purchase.",
                    "GENERAL MEETINGS: All general meetings other than annual general meeting shall be called extraordinary general meetings.",
                    f"BOARD OF DIRECTORS: The first directors of the Company shall be {r.name()} and {r.name()}."])


# ------------------------------------------------------------------ 14 GST
def gst(r: R, v: int):
    city = r.city()
    co = r.company()
    g = r.gstin(city[3])
    y, fy = _fy(r)
    if v == 0:
        return D(header=["Government of India"], title="Form GST REG-06", subtitle=["[See Rule 10(1)]", "Registration Certificate"],
                 kv=[("Registration Number", g), ("1. Legal Name", co), ("2. Trade Name, if any", co.split()[0] + " " + r.choice(["Enterprises", "Traders", "Store"])),
                     ("3. Constitution of Business", r.choice(["Private Limited Company", "Proprietorship", "Partnership"])),
                     ("4. Address of Principal Place of Business", r.address(city)), ("5. Date of Liability", r.fmt_date(r.date(2017, 2023), 0)),
                     ("6. Period of Validity", "From " + r.fmt_date(r.date(2017, 2023), 0) + " To NA"), ("7. Type of Registration", "Regular"),
                     ("8. Particulars of Approving Authority", "Goods and Services Tax Officer")],
                 footer=["Signature valid", "Digitally signed by DS GOODS AND SERVICES TAX NETWORK", "Annexure A - Details of Additional Places of Business"])
    if v == 1:
        rows = [["(a) Outward taxable supplies (other than zero rated, nil rated and exempted)"] + [inr(r.r.uniform(1e5, 5e7)) for _ in range(5)],
                ["(b) Outward taxable supplies (zero rated)"] + ["0.00"] * 5,
                ["(c) Other outward supplies (Nil rated, exempted)"] + [inr(r.r.uniform(0, 1e5))] + ["0.00"] * 4,
                ["(d) Inward supplies (liable to reverse charge)"] + [inr(r.r.uniform(0, 1e5)) for _ in range(5)]]
        return D(title="FORM GSTR-3B", subtitle=["[See rule 61(5)]", f"Year {fy}  Month: {r.choice(MONTHS)}"],
                 kv=[("1. GSTIN", g), ("2(a). Legal name of the registered person", co), ("2(b). Trade name, if any", co.split()[0])],
                 tables=[{"header": ["3.1 Nature of Supplies", "Total Taxable value", "Integrated Tax", "Central Tax", "State/UT Tax", "Cess"], "rows": rows},
                         {"header": ["4. Eligible ITC", "Integrated Tax", "Central Tax", "State/UT Tax"],
                          "rows": [["(A) ITC Available", inr(r.r.uniform(1e4, 1e6)), inr(r.r.uniform(1e4, 1e6)), inr(r.r.uniform(1e4, 1e6))]]}],
                 footer=["Verification: I hereby solemnly affirm and declare that the information given herein above is true and correct."])
    if v == 2:
        rows = [[r.gstin(r.city()[3]), f"INV/{y}/{r.digits(4)}", r.fmt_date(r.date(y, y), 0), inr(r.r.uniform(1e4, 1e6)), r.choice(["18", "12", "5", "28"])] for _ in range(r.randint(5, 18))]
        return D(title="FORM GSTR-1", subtitle=["Details of outward supplies of goods or services", f"Financial Year {fy}  Tax Period {r.choice(MONTHS)}"],
                 kv=[("GSTIN", g), ("Legal name of the registered person", co), ("ARN", "AA" + r.digits(13))],
                 tables=[{"header": ["4A - Taxable outward supplies made to registered persons (B2B): GSTIN of recipient", "Invoice No.", "Invoice date", "Taxable value", "Rate (%)"], "rows": rows},
                         {"header": ["12 - HSN-wise summary of outward supplies: HSN", "Total Quantity", "Total Value"], "rows": [[r.digits(4), str(r.randint(10, 9000)), inr(r.r.uniform(1e4, 1e6))] for _ in range(3)]}])
    # 3 held out: annual return
    return D(title="FORM GSTR-9", subtitle=["(See rule 80)", "Annual Return", f"Financial Year {fy}"],
             kv=[("GSTIN", g), ("Legal Name", co), ("Trade Name (if any)", co.split()[0])],
             tables=[{"header": ["Pt. II Details of Outward and inward supplies made during the financial year", "Taxable Value", "Central Tax", "State Tax / UT Tax", "Integrated Tax"],
                      "rows": [["(A) Supplies made to un-registered persons (B2C)", inr(r.r.uniform(1e5, 1e7)), inr(r.r.uniform(1e4, 1e6)), inr(r.r.uniform(1e4, 1e6)), "0.00"],
                               ["(B) Supplies made to registered persons (B2B)", inr(r.r.uniform(1e5, 1e7)), inr(r.r.uniform(1e4, 1e6)), inr(r.r.uniform(1e4, 1e6)), inr(r.r.uniform(0, 1e6))]]},
                     {"header": ["Pt. V Particulars of the transactions for the previous FY declared in returns of April to September of current FY", "Amount"], "rows": [["Total", inr(r.r.uniform(0, 1e5))]]}])


# ------------------------------------------------------------------ 15 audited financial statements
def audited_fs(r: R, v: int):
    co = r.company(r.choice(["Private Limited", "Limited"])).upper()
    y = r.randint(2018, 2024)
    unit = r.choice(["Rs. in lakhs", "Rs. in thousands", "Amount in Rs."])
    auditor = [f"As per our report of even date", f"For {r.f.last_name()} & {r.choice(['Associates', 'Co.', 'Co. LLP'])}, Chartered Accountants",
               f"Firm Registration No. {r.digits(6)}{r.choice(['W', 'S', 'N', 'E', 'C'])}", f"CA {r.name()}, Partner, Membership No. {r.digits(6)}",
               f"UDIN: {r.digits(8)}{r.letters(6)}{r.digits(4)}", f"For and on behalf of the Board of Directors of {co}"]

    def amt():
        return inr(r.r.uniform(10, 9e4))
    if v == 0:
        rows = [["I. EQUITY AND LIABILITIES", "", "", ""], ["(1) Shareholders' funds", "", "", ""], ["(a) Share capital", "3", amt(), amt()],
                ["(b) Reserves and surplus", "4", amt(), amt()], ["(2) Non-current liabilities", "", "", ""], ["(a) Long-term borrowings", "5", amt(), amt()],
                ["(3) Current liabilities", "", "", ""], ["(a) Short-term borrowings", "6", amt(), amt()], ["(b) Trade payables", "7", amt(), amt()],
                ["TOTAL", "", amt(), amt()], ["II. ASSETS", "", "", ""], ["(1) Non-current assets", "", "", ""],
                ["(a) Property, Plant and Equipment", "8", amt(), amt()], ["(2) Current assets", "", "", ""], ["(a) Inventories", "9", amt(), amt()],
                ["(b) Trade receivables", "10", amt(), amt()], ["(c) Cash and cash equivalents", "11", amt(), amt()], ["TOTAL", "", amt(), amt()]]
        return D(header=[co], title=f"Balance Sheet as at 31st March {y}", subtitle=[f"({unit})"],
                 tables=[{"header": ["Particulars", "Note No.", f"As at 31.03.{y}", f"As at 31.03.{y - 1}"], "rows": rows}], footer=auditor)
    if v == 1:
        rows = [["I. Revenue from operations", "12", amt(), amt()], ["II. Other income", "13", amt(), amt()], ["III. Total Income (I + II)", "", amt(), amt()],
                ["IV. Expenses: Cost of materials consumed", "14", amt(), amt()], ["Employee benefits expense", "15", amt(), amt()],
                ["Finance costs", "16", amt(), amt()], ["Depreciation and amortisation expense", "8", amt(), amt()], ["Other expenses", "17", amt(), amt()],
                ["V. Profit before tax", "", amt(), amt()], ["VI. Tax expense: (1) Current tax (2) Deferred tax", "", amt(), amt()],
                ["VII. Profit for the year", "", amt(), amt()], ["VIII. Earnings per equity share: Basic & Diluted", "", f"{r.randint(1, 90)}.{r.digits(2)}", f"{r.randint(1, 90)}.{r.digits(2)}"]]
        return D(header=[co], title=f"Statement of Profit and Loss for the year ended 31st March {y}", subtitle=[f"({unit})"],
                 tables=[{"header": ["Particulars", "Note", f"FY {y - 1}-{str(y)[2:]}", f"FY {y - 2}-{str(y - 1)[2:]}"], "rows": rows}], footer=auditor)
    if v == 2:
        return D(title="INDEPENDENT AUDITOR'S REPORT", subtitle=[f"To the Members of {co}", "Report on the Audit of the Standalone Financial Statements"],
                 paras=[f"Opinion: We have audited the accompanying standalone financial statements of {co} (\"the Company\"), which comprise the Balance Sheet as at 31st March {y}, the Statement of Profit and Loss and the Statement of Cash Flows for the year then ended, and notes to the financial statements.",
                        "In our opinion and to the best of our information and according to the explanations given to us, the aforesaid financial statements give a true and fair view in conformity with the accounting principles generally accepted in India.",
                        "Basis for Opinion: We conducted our audit in accordance with the Standards on Auditing (SAs) specified under section 143(10) of the Companies Act, 2013.",
                        "Key Audit Matters: Key audit matters are those matters that, in our professional judgment, were of most significance in our audit.",
                        "Report on Other Legal and Regulatory Requirements: As required by the Companies (Auditor's Report) Order, 2020 (\"CARO 2020\"), we give in the Annexure A a statement on the matters specified."],
                 footer=auditor[1:5])
    # 3 held out: cash flow statement
    rows = [["A. Cash flow from operating activities", amt(), amt()], ["Net profit before tax", amt(), amt()], ["Adjustments for: Depreciation", amt(), amt()],
            ["Operating profit before working capital changes", amt(), amt()], ["B. Cash flow from investing activities", amt(), amt()],
            ["Purchase of property, plant and equipment", amt(), amt()], ["C. Cash flow from financing activities", amt(), amt()],
            ["Proceeds from long-term borrowings", amt(), amt()], ["Net increase / (decrease) in cash and cash equivalents (A+B+C)", amt(), amt()],
            ["Cash and cash equivalents at the end of the year", amt(), amt()]]
    return D(header=[co], title=f"Cash Flow Statement for the year ended 31 March {y}", subtitle=[f"({unit})"],
             tables=[{"header": ["Particulars", f"31-03-{y}", f"31-03-{y - 1}"], "rows": rows}], footer=auditor)


# ------------------------------------------------------------------ 0 out of scope (hard negatives)
def out_of_scope(r: R, v: int):
    city = r.city()
    if v == 0:   # tax invoice (looks GST-ish)
        co = r.company()
        items = [[r.choice(["Office chair", "Printer toner", "Laptop bag", "Consulting services", "Annual maintenance"]), r.digits(4), str(r.randint(1, 20)),
                  inr(r.r.uniform(100, 5e4)), inr(r.r.uniform(1e3, 1e5)), "9%", "9%", inr(r.r.uniform(1e3, 1.2e5))] for _ in range(r.randint(1, 8))]
        return D(header=[co, r.address(city), "GSTIN: " + r.gstin(city[3])], title="TAX INVOICE",
                 kv=[("Invoice No.", f"INV-{r.digits(5)}"), ("Invoice Date", r.fmt_date(r.date())), ("Bill To", r.company()), ("Place of Supply", city[1])],
                 tables=[{"header": ["Description", "HSN/SAC", "Qty", "Rate", "Taxable Value", "CGST", "SGST", "Total"], "rows": items}],
                 footer=["Amount in words: Rupees " + r.choice(["Twelve Thousand", "Forty Five Thousand", "One Lakh Two Thousand"]) + " Only", "Authorised Signatory"])
    if v == 1:   # CV (mentions class X / XII)
        return D(title="CURRICULUM VITAE", header=[r.name().upper(), r.f.email(), "+91 9" + r.digits(9)],
                 paras=["Career Objective: To work in a challenging environment that utilises my skills.",
                        f"Education: B.Com, {r.f.last_name()} College ({r.randint(2008, 2020)}) - {r.randint(55, 90)}%; Class XII (CBSE) - {r.randint(60, 95)}%; Class X (CBSE) - {r.randint(60, 98)}%",
                        f"Experience: {r.f.job()} at {r.company()} ({r.randint(1, 10)} years).",
                        "Skills: MS Excel, Tally ERP 9, GST filing, communication.", "Declaration: I hereby declare that the above information is true."])
    if v == 2:   # offer letter (salary words)
        ctc = r.r.uniform(3e5, 4e6)
        return D(header=[r.company(), r.address(city)], title="OFFER OF EMPLOYMENT",
                 paras=[f"Dear {r.name()},", f"We are pleased to offer you the position of {r.f.job()} at our {city[0]} office.",
                        f"Your annual Cost to Company (CTC) will be Rs. {inr(ctc, False)}, the break-up of which is given in Annexure A.",
                        "Your appointment is subject to satisfactory reference checks and submission of relieving letter.", "Please sign and return a copy as acceptance."],
                 tables=[{"header": ["Annexure A - Component", "Annual (Rs.)"], "rows": [["Basic", inr(ctc * .4, False)], ["HRA", inr(ctc * .2, False)], ["Flexible benefits", inr(ctc * .4, False)]]}],
                 footer=["HR Department"])
    # 3: letter to branch manager
    bank, _ = r.bank()
    return D(paras=["To,", "The Branch Manager,", f"{bank}, {city[0]} Branch", f"Date: {r.fmt_date(r.date())}",
                    "Subject: " + r.choice(["Request for issuance of new cheque book", "Request for closure of savings account", "Request to update mobile number", "Request for stop payment of cheque"]),
                    "Respected Sir/Madam,", f"I, {r.name()}, holding account number {r.account()}, request you to kindly process the above at the earliest.",
                    "Thanking you,", "Yours faithfully,"])


GENERATORS = {1: bank_statement, 2: legal_contract, 3: proof_of_identity, 4: proof_of_address, 5: loan_application,
              6: salary_slip, 7: itr, 8: property_doc, 9: cc_application, 10: cc_statement, 11: class10, 12: class12,
              13: company_const, 14: gst, 15: audited_fs, 0: out_of_scope}


def generate(cls: int, variant: int, seed: int):
    return GENERATORS[cls](R(seed), variant)
