"""
Mock tools for the customer support agent.

These tools simulate common customer support operations that an agent might use
to handle inquiries, search knowledge bases, and manage tickets.
"""
from typing import Any,Dict,List,Optional, Dict, List, Optional, Any
from datetime import datetime


def search_knowledge_base(query: str, category: Optional[str] = None) -> Dict[str, Any]:
    """
    Search the knowledge base for relevant articles.

    Args:
        query: Search query
        category: Optional category filter (e.g., 'billing', 'technical', 'account')

    Returns:
        Dictionary with search results
    """
    # Mock knowledge base articles
    kb_articles = [
        {
            "id": "KB001",
            "title": "How to Reset Your Password",
            "category": "account",
            "keywords": ["password", "reset", "login", "forgot"],
            "summary": "Step-by-step guide to reset your account password",
            "url": "https://support.example.com/kb001"
        },
        {
            "id": "KB002",
            "title": "Billing and Payment Issues",
            "category": "billing",
            "keywords": ["billing", "payment", "charge", "invoice", "refund"],
            "summary": "Common billing questions and payment troubleshooting",
            "url": "https://support.example.com/kb002"
        },
        {
            "id": "KB003",
            "title": "Technical Setup Guide",
            "category": "technical",
            "keywords": ["setup", "install", "configure", "technical"],
            "summary": "Complete guide for initial setup and configuration",
            "url": "https://support.example.com/kb003"
        },
        {
            "id": "KB004",
            "title": "Account Suspension and Recovery",
            "category": "account",
            "keywords": ["suspended", "locked", "banned", "recover", "account"],
            "summary": "How to recover a suspended or locked account",
            "url": "https://support.example.com/kb004"
        },
        {
            "id": "KB005",
            "title": "Cancellation and Refund Policy",
            "category": "billing",
            "keywords": ["cancel", "refund", "return", "money back"],
            "summary": "Information about cancellations and refund requests",
            "url": "https://support.example.com/kb005"
        }
    ]

    # Filter by category if provided
    if category:
        kb_articles = [a for a in kb_articles if a["category"] == category.lower()]

    # Score articles by keyword matches
    query_words = query.lower().split()
    scored_articles = []

    for article in kb_articles:
        score = 0
        for word in query_words:
            if word in article["title"].lower():
                score += 3
            if any(word in keyword for keyword in article["keywords"]):
                score += 2
            if word in article["summary"].lower():
                score += 1

        if score > 0:
            scored_articles.append({
                **article,
                "relevance_score": score
            })

    # Sort by relevance
    scored_articles.sort(key=lambda x: x["relevance_score"], reverse=True)

    return {
        "query": query,
        "category_filter": category,
        "results_count": len(scored_articles),
        "results": scored_articles[:3]  # Return top 3
    }


def check_account_status(customer_id: str) -> Dict[str, Any]:
    """
    Check the status of a customer account.

    Args:
        customer_id: Customer account identifier

    Returns:
        Dictionary with account status information
    """
    # Mock account data
    # In a real system, this would query a database
    mock_accounts = {
        "CUST001": {
            "status": "active",
            "plan": "premium",
            "since": "2023-01-15",
            "last_payment": "2024-11-01",
            "payment_status": "current"
        },
        "CUST002": {
            "status": "suspended",
            "plan": "basic",
            "since": "2023-06-20",
            "last_payment": "2024-09-15",
            "payment_status": "overdue",
            "suspension_reason": "payment_failed"
        }
    }

    account = mock_accounts.get(customer_id, {
        "status": "not_found",
        "message": f"No account found with ID: {customer_id}"
    })

    if account.get("status") != "not_found":
        account["customer_id"] = customer_id
        account["checked_at"] = datetime.now().isoformat()

    return account


def create_support_ticket(
    subject: str,
    description: str,
    priority: str = "medium",
    category: str = "general"
) -> Dict[str, Any]:
    """
    Create a new support ticket.

    Args:
        subject: Ticket subject/title
        description: Detailed description of the issue
        priority: Ticket priority (low, medium, high, urgent)
        category: Ticket category (technical, billing, account, general)

    Returns:
        Dictionary with created ticket information
    """
    # Generate mock ticket ID
    ticket_id = f"TKT-{datetime.now().strftime('%Y%m%d')}-{hash(subject) % 10000:04d}"

    # Determine estimated response time based on priority
    response_times = {
        "urgent": "1 hour",
        "high": "4 hours",
        "medium": "24 hours",
        "low": "48 hours"
    }

    return {
        "ticket_id": ticket_id,
        "subject": subject,
        "description": description,
        "priority": priority,
        "category": category,
        "status": "open",
        "created_at": datetime.now().isoformat(),
        "estimated_response": response_times.get(priority, "24 hours"),
        "assigned_to": "support_team"
    }


def check_service_status() -> Dict[str, Any]:
    """
    Check the current status of services.

    Returns:
        Dictionary with service status information
    """
    # Mock service status
    return {
        "overall_status": "operational",
        "last_checked": datetime.now().isoformat(),
        "services": [
            {
                "name": "API",
                "status": "operational",
                "uptime_percent": 99.9
            },
            {
                "name": "Web Application",
                "status": "operational",
                "uptime_percent": 99.95
            },
            {
                "name": "Database",
                "status": "operational",
                "uptime_percent": 99.99
            },
            {
                "name": "Email Service",
                "status": "degraded",
                "uptime_percent": 98.5,
                "issue": "Slight delays in email delivery"
            }
        ],
        "incidents": [],
        "scheduled_maintenance": []
    }


def lookup_order_status(order_id: str) -> Dict[str, Any]:
    """
    Look up the status of an order.

    Args:
        order_id: Order identifier

    Returns:
        Dictionary with order status and tracking information
    """
    # Mock order data
    mock_orders = {
        "ORD12345": {
            "status": "shipped",
            "placed_date": "2024-11-15",
            "shipped_date": "2024-11-16",
            "tracking_number": "TRK9876543210",
            "estimated_delivery": "2024-11-25",
            "items_count": 2
        },
        "ORD12346": {
            "status": "processing",
            "placed_date": "2024-11-22",
            "shipped_date": None,
            "tracking_number": None,
            "estimated_delivery": "2024-11-30",
            "items_count": 1
        },
        "ORD12347": {
            "status": "delivered",
            "placed_date": "2024-11-10",
            "shipped_date": "2024-11-11",
            "delivered_date": "2024-11-18",
            "tracking_number": "TRK1234567890",
            "items_count": 3
        }
    }

    order = mock_orders.get(order_id, {
        "status": "not_found",
        "message": f"No order found with ID: {order_id}"
    })

    if order.get("status") != "not_found":
        order["order_id"] = order_id
        order["checked_at"] = datetime.now().isoformat()

    return order


def escalate_to_specialist(
    issue_type: str,
    priority: str = "normal",
    notes: str = ""
) -> Dict[str, Any]:
    """
    Escalate an issue to a specialist team.

    Args:
        issue_type: Type of issue (billing_dispute, technical_advanced, account_security, etc.)
        priority: Escalation priority (normal, high, urgent)
        notes: Additional notes for the specialist

    Returns:
        Dictionary with escalation confirmation
    """
    # Determine which team to escalate to
    team_mapping = {
        "billing_dispute": "Billing Specialists",
        "technical_advanced": "Technical Support L2",
        "account_security": "Security Team",
        "refund_request": "Billing Specialists",
        "data_recovery": "Technical Support L3",
        "legal_issue": "Legal Department"
    }

    assigned_team = team_mapping.get(issue_type, "General Support Escalation")

    # Expected response times
    response_times = {
        "urgent": "30 minutes",
        "high": "2 hours",
        "normal": "4 hours"
    }

    escalation_id = f"ESC-{datetime.now().strftime('%Y%m%d')}-{hash(notes) % 10000:04d}"

    return {
        "escalation_id": escalation_id,
        "issue_type": issue_type,
        "assigned_to": assigned_team,
        "priority": priority,
        "status": "escalated",
        "created_at": datetime.now().isoformat(),
        "expected_response": response_times.get(priority, "4 hours"),
        "notes": notes
    }


def get_common_solutions(issue_keyword: str) -> Dict[str, Any]:
    """
    Get common solutions for frequently encountered issues.

    Args:
        issue_keyword: Keyword describing the issue

    Returns:
        Dictionary with common solutions
    """
    solutions_db = {
        "password": {
            "issue": "Password Reset Issues",
            "solutions": [
                "Click 'Forgot Password' on the login page",
                "Check spam folder for reset email",
                "Ensure you're using the email associated with your account",
                "Try a different browser if the reset link doesn't work"
            ]
        },
        "slow": {
            "issue": "Performance Issues",
            "solutions": [
                "Clear browser cache and cookies",
                "Disable browser extensions temporarily",
                "Check your internet connection speed",
                "Try using a different device or browser"
            ]
        },
        "error": {
            "issue": "Error Messages",
            "solutions": [
                "Note the exact error message and code",
                "Try refreshing the page",
                "Log out and log back in",
                "Clear your browser cache",
                "Check service status page for known issues"
            ]
        },
        "payment": {
            "issue": "Payment Problems",
            "solutions": [
                "Verify your payment information is current",
                "Check with your bank for declined transactions",
                "Ensure sufficient funds are available",
                "Try a different payment method",
                "Contact your bank to authorize the charge"
            ]
        },
        "access": {
            "issue": "Access/Login Problems",
            "solutions": [
                "Verify you're using the correct email/username",
                "Reset your password if needed",
                "Check if account is active (not suspended)",
                "Disable VPN temporarily if using one",
                "Try incognito/private browsing mode"
            ]
        }
    }

    # Find matching solutions
    keyword_lower = issue_keyword.lower()
    for key, value in solutions_db.items():
        if key in keyword_lower or keyword_lower in key:
            return {
                "keyword": issue_keyword,
                "matched": key,
                "issue_type": value["issue"],
                "solutions": value["solutions"],
                "solutions_count": len(value["solutions"])
            }

    # Default response if no match
    return {
        "keyword": issue_keyword,
        "matched": None,
        "issue_type": "General Issue",
        "solutions": [
            "Search our knowledge base for specific guidance",
            "Contact support for personalized assistance",
            "Check our FAQ section for common questions"
        ],
        "solutions_count": 3
    }
