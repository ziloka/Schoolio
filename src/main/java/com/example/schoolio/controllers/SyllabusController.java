package com.example.schoolio.controllers;

import java.io.IOException;
import java.io.InputStream;
import java.security.GeneralSecurityException;
import java.time.LocalDate;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.text.PDFTextStripper;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.scheduling.config.Task;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.core.type.TypeReference;
import com.google.api.client.googleapis.javanet.GoogleNetHttpTransport;
import com.google.api.client.http.javanet.NetHttpTransport;
import com.google.api.client.json.JsonFactory;
import com.google.api.client.json.gson.GsonFactory;
import com.google.api.services.calendar.Calendar;
import com.google.api.services.calendar.model.Event;
import com.google.api.services.calendar.model.EventDateTime;
import com.google.auth.http.HttpCredentialsAdapter;
import com.google.auth.oauth2.GoogleCredentials;

// @SpringBootApplication
import org.springframework.ai.chat.client.ChatClient;

@RestController
public class SyllabusController {

    private static final String APPLICATION_NAME = "Syllabus to Calendar";
    private static final JsonFactory JSON_FACTORY = GsonFactory.getDefaultInstance();
    private static final List<String> SCOPES = Collections.singletonList("https://www.googleapis.com/auth/calendar.events");

    private final ChatClient chatClient;

    public SyllabusController(ChatClient.Builder chatClientBuilder) {
        this.chatClient = chatClientBuilder.build();
    }

    @GetMapping("/upload-syllabus")
    public ResponseEntity<String> getUploadSyllabus() {
        System.out.println("hellooo");
        HttpHeaders headers = new HttpHeaders();
        headers.add("Location", "/");
        return new ResponseEntity<String>(headers,HttpStatus.FOUND);
    }

    /**
     * Endpoint to upload a syllabus PDF and create calendar events.
     * @param file The multipart file containing the PDF syllabus.
     * @param startDate The start date of classes in 'MM-dd-yyyy' format.
     * @return A ResponseEntity with a success message or an error message.
     */
    @PostMapping("/upload-syllabus")
    public ResponseEntity<String> uploadSyllabus(@RequestParam("file") MultipartFile file, @RequestParam("section") String section) {
        if (file.isEmpty()) {
            return ResponseEntity.badRequest().body("Please upload a file.");
        }

        try (PDDocument document = PDDocument.load(file.getInputStream())) {
            // Step 1: Extract text
            PDFTextStripper stripper = new PDFTextStripper();
            String syllabusText = stripper.getText(document);
            String sectionSchedule = extractSectionSchedule(syllabusText);

            // Step 2: Build AI prompt
            String promptText = """
                You are a syllabus parser. 
                Extract all assignments, projects, exams, and quizzes from the syllabus. 
                Return them ONLY as JSON in this format:
                [
                { "title": "Assignment 1", "dueDate": "2025-09-20", "priority": 6 },
                { "title": "Quiz 1", "dueDate": "2025-09-25", "priority": 4 }
                ]

                Syllabus:
                """ + syllabusText;

            Prompt prompt = new Prompt(new UserMessage(promptText));
            ChatResponse response = chatClient.prompt(prompt).call().chatResponse();
            String resultJson = response.getResult().getOutput().getText();

            // Step 3: Parse JSON into Java objects
            ObjectMapper mapper = new ObjectMapper();
            List<Task> tasks = mapper.readValue(resultJson, new TypeReference<List<Task>>() {});

            // Step 4: Create Google Calendar events
            Calendar calendarService = getCalendarService();
            for (Task task : tasks) {
                Event event = new Event()
                    .setSummary(task.getTitle())
                    .setDescription("Priority: " + task.getPriority());

                EventDateTime due = new EventDateTime()
                    .setDate(new com.google.api.client.util.DateTime(task.getDueDate()));
                event.setStart(due).setEnd(due);

                calendarService.events().insert("primary", event).execute();
            }

            return ResponseEntity.ok("Successfully created " + tasks.size() + " events!");

        } catch (Exception e) {
            e.printStackTrace();
            return ResponseEntity.status(500).body("Error: " + e.getMessage());
        }
    }

    private String extractSectionSchedule(String syllabusText) {
        Pattern schedulePattern = Pattern.compile(
            "(?is)(?:course\\s+)?schedule\\s*:?[ \\t]*\\R(.*?)(?=\\R\\s*[A-Z][^\\R]{0,60}\\R|\\z)");
        Matcher matcher = schedulePattern.matcher(syllabusText);
        return matcher.find() ? matcher.group(1).trim() : syllabusText;
    }

    static class Task {
        private String title;
        private String dueDate;
        private String priority;

        public String getTitle() {
            return title;
        }

        public void setTitle(String title) {
            this.title = title;
        }

        public String getDueDate() {
            return dueDate;
        }

        public void setDueDate(String dueDate) {
            this.dueDate = dueDate;
        }

        public String getPriority() {
            return priority;
        }

        public void setPriority(String priority) {
            this.priority = priority;
        }
    }

    /**
     * Creates Google Calendar events by parsing the syllabus text.
     * This is a simplified parser and will need to be adapted for different syllabus formats.
     * @param syllabusText The extracted text from the PDF.
     * @param firstDayOfClass The date of the first day of class.
     * @param calendarService The Google Calendar service.
     * @return A list of created event IDs.
     * @throws IOException
     */
    private List<String> createEventsFromSyllabus(String syllabusText, LocalDate firstDayOfClass, Calendar calendarService) throws IOException {
        List<String> createdEventIds = new ArrayList<>();
        
        // This regex looks for "Week" followed by a number and then captures everything until the next "Week" or the end of the document.
        // It's a very simple pattern and may need to be adjusted.
        Pattern weekPattern = Pattern.compile("Week\\s*(\\d+)(.*?)(?=Week\\s*\\d+|\\Z)", Pattern.DOTALL | Pattern.CASE_INSENSITIVE);
        Matcher matcher = weekPattern.matcher(syllabusText);

        while (matcher.find()) {
            int weekNumber = Integer.parseInt(matcher.group(1));
            String weekContent = matcher.group(2);

            // Calculate the date for this week based on the start date
            // Assuming each week starts on the same day of the week as the first day of class
            LocalDate weekStartDate = firstDayOfClass.plusWeeks(weekNumber - 1);

            // A simple regex to find assignments or readings.
            // This is a placeholder and should be made more robust
            Pattern assignmentPattern = Pattern.compile("(Assignment|Reading|Due):\\s*(.*?)(?=\\n)", Pattern.CASE_INSENSITIVE);
            Matcher assignmentMatcher = assignmentPattern.matcher(weekContent);

            while (assignmentMatcher.find()) {
                String eventTitle = assignmentMatcher.group(2).trim();
                LocalDate eventDate = weekStartDate; // A simple assumption for now, could be improved

                // Create the event
                Event event = new Event()
                    .setSummary(eventTitle)
                    .setDescription("Syllabus event for Week " + weekNumber);

                EventDateTime start = new EventDateTime()
                    .setDate(new com.google.api.client.util.DateTime(eventDate.toString()));
                event.setStart(start);

                EventDateTime end = new EventDateTime()
                    .setDate(new com.google.api.client.util.DateTime(eventDate.toString()));
                event.setEnd(end);

                // Insert the event into the user's primary calendar
                String calendarId = "primary"; // Or the user's specific calendar ID
                Event createdEvent = calendarService.events().insert(calendarId, event).execute();
                System.out.println("Created event: " + createdEvent.getHtmlLink());
                createdEventIds.add(createdEvent.getId());
            }
        }
        return createdEventIds;
    }

    /**
     * Creates and returns a Google Calendar service.
     * IMPORTANT: This method assumes a service account or user credentials are set up.
     * You need to replace this with your actual authentication logic.
     * @return Calendar service.
     * @throws IOException
     * @throws GeneralSecurityException
     */
    private Calendar getCalendarService() throws IOException, GeneralSecurityException {
        // --- AUTHENTICATION ---
        // This is a placeholder for your authentication logic.
        // You would typically use a service account or an OAuth 2.0 flow.
        // For local testing, you can use a service account JSON file.
        // Download your service account key file from the Google Cloud Console and save it.
        // Example with Service Account:
        // GoogleCredentials credentials = ServiceAccountCredentials.fromStream(
        //         getClass().getResourceAsStream("/path/to/your-service-account-key.json"));
        // Example with User Credentials:
        // You'll need to set up OAuth 2.0 and handle the user consent flow.
        // For a simple local application, you can use the OAuth 2.0 flow with a localhost redirect.

        // Placeholder for credentials - YOU MUST REPLACE THIS
        GoogleCredentials credentials;
        try (InputStream credentialsStream = getClass().getResourceAsStream("/credentials.json")) {
            credentials = GoogleCredentials.fromStream(credentialsStream).createScoped(SCOPES);
        } catch (Exception e) {
            throw new IOException("Could not load Google credentials from 'credentials.json'. " +
                                  "Please ensure the file is in your classpath and contains valid credentials.", e);
        }

        NetHttpTransport httpTransport = GoogleNetHttpTransport.newTrustedTransport();
        return new Calendar.Builder(httpTransport, JSON_FACTORY, new HttpCredentialsAdapter(credentials))
            .setApplicationName(APPLICATION_NAME)
            .build();
    }
}
